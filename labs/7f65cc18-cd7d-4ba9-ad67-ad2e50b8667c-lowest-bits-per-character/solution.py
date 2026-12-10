# --- cell 1 ---
import math
import os
import time
from collections import Counter, defaultdict

# PyTorch is optional: with it, an LSTM is trained and mixed with the n-gram;
# without it, the n-gram model is used on its own (pure Python, no other deps).
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

ORDER = 10          # n-gram order (context of up to 9 characters)
HIDDEN = 192        # LSTM width
SEQ = 64            # truncated-BPTT length
BATCH = 32          # parallel training streams
LR = 1.2e-2         # peak AdamW learning rate, linearly decayed to the deadline
RESET = 0.1         # chance per step that a stream restarts from a random offset
VAL_CHARS = 30000   # tail of the training text held out to fit mixture weights
EPS = 1e-4          # mass given to a uniform floor (covers unseen characters)
NENT = 4            # entropy buckets for the mixture gate


# ---------------------------------------------------------------- n-gram ----

class KneserNey:
    """Interpolated modified Kneser-Ney character n-gram."""

    def __init__(self, text, order, vocab_size):
        self.N = order
        self.V = vocab_size
        L = len(text)
        raw = [Counter(text[i:i + k + 1] for i in range(L - k)) for k in range(order)]
        tabs = [None] * order
        tabs[order - 1] = raw[order - 1]          # top order: raw counts
        for k in range(order - 1):                # lower orders: continuation counts
            cc = Counter()
            for g in raw[k + 1]:
                cc[g[1:]] += 1
            tabs[k] = cc
        del raw
        self.tabs, self.ctx, self.D = tabs, [], []
        for k in range(order):
            tot = defaultdict(int)
            nn_ = defaultdict(lambda: [0, 0, 0])
            hist = Counter()
            for g, c in tabs[k].items():
                h = g[:-1]
                tot[h] += c
                nn_[h][min(c, 3) - 1] += 1
                if c <= 4:
                    hist[c] += 1
            n1, n2, n3, n4 = hist[1], hist[2], hist[3], hist[4]
            Y = n1 / max(n1 + 2 * n2, 1)
            D1 = max(1 - 2 * Y * n2 / max(n1, 1), 0.05)
            D2 = max(2 - 3 * Y * n3 / max(n2, 1), 0.05)
            D3 = max(3 - 4 * Y * n4 / max(n3, 1), 0.05)
            self.D.append((D1, D2, D3))
            self.ctx.append({h: (t, D1 * nn_[h][0] + D2 * nn_[h][1] + D3 * nn_[h][2])
                             for h, t in tot.items()})

    def logprob(self, seq, feats=None):
        """Causal log-probs; optionally appends a context-depth bucket per char to feats."""
        N, tabs, ctxs, Ds = self.N, self.tabs, self.ctx, self.D
        base = 1.0 / (self.V + 1)
        out = []
        for i, a in enumerate(seq):
            p = base
            kd = td = 0
            for k in range(min(N - 1, i) + 1):
                h = seq[i - k:i]
                st = ctxs[k].get(h)
                if st is None:
                    break
                kd, td = k, st[0]
                t, g = st
                c = tabs[k].get(h + a, 0)
                if c:
                    p = (c - Ds[k][min(c, 3) - 1]) / t + g / t * p
                else:
                    p = g / t * p
            out.append(math.log(p))
            if feats is not None:
                feats.append(kd * 3 + (0 if td < 4 else 1 if td < 32 else 2))
        return out


# ------------------------------------------------------------------ LSTM ----

if HAVE_TORCH:
    class CharLSTM(nn.Module):
        def __init__(self, V, d):
            super().__init__()
            self.e = nn.Embedding(V, d)
            self.r = nn.LSTM(d, d, 1, batch_first=True)
            self.out = nn.Linear(d, V)

        def forward(self, x, h=None):
            y, h = self.r(self.e(x), h)
            return self.out(y), h


def _budget(n):
    return 45.0 if n <= 400_000 else 120.0


def _logaddexp(a, b):
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _bucket(edges, e):
    b = 0
    while b < len(edges) and e > edges[b]:
        b += 1
    return b


def _encode(model, s):
    stoi, unk = model["stoi"], model["UNK"]
    return [stoi.get(c, unk) for c in s]


def _net_logprob(model, seq):
    """Network log p(seq[i] | seq[:i]) and predictive entropy, whole segment as context."""
    ids = _encode(model, seq)
    x = torch.tensor([[model["BOS"]] + ids[:-1]], dtype=torch.long)
    with torch.no_grad():
        lp = F.log_softmax(model["net"](x)[0][0].double(), -1)
        tgt = torch.tensor(ids, dtype=torch.long)
        lt = lp[torch.arange(len(ids)), tgt]
        ent = -(lp.exp() * lp).sum(-1)
    return lt.tolist(), ent.tolist()


def _train_net(model, text, t_end):
    try:
        ncpu = len(os.sched_getaffinity(0))
    except Exception:
        ncpu = os.cpu_count() or 1
    if torch.get_num_threads() > ncpu:
        torch.set_num_threads(ncpu)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1)
    V, T, B = model["V"], SEQ, BATCH
    data = torch.tensor(_encode(model, text), dtype=torch.long)
    net = CharLSTM(V, HIDDEN)
    decay = [p for p in net.parameters() if p.dim() >= 2]
    nodecay = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                             {"params": nodecay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.99))
    offs = torch.arange(T)
    pos = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    fresh = torch.ones(B, dtype=torch.bool)
    hid = None
    t0 = time.time()
    total = max(t_end - t0, 1e-3)
    step = 0
    net.train()
    while True:
        frac = (time.time() - t0) / total
        if frac >= 1:
            break
        lr = LR * min(1.0, (step + 1) / 50) * max(0.02, 1 - frac)
        for grp in opt.param_groups:
            grp["lr"] = lr
        # stateful streams over the text; some restart at random offsets with BOS and zero state
        rst = (torch.rand(B, generator=gen) < RESET) | (pos + T + 1 >= len(data))
        pos[rst] = torch.randint(0, len(data) - T - 1, (int(rst.sum()),), generator=gen)
        fresh = fresh | rst
        y = data[pos[:, None] + offs]
        prev = data[(pos - 1).clamp(min=0)]
        x0 = torch.where(fresh, torch.full_like(prev, model["BOS"]), prev)
        x = torch.cat([x0[:, None], y[:, :-1]], 1)
        if hid is not None:
            keep = (~fresh).float()[None, :, None]
            hid = tuple(hh.detach() * keep for hh in hid)
        logits, hid = net(x, hid)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        pos += T
        fresh = torch.zeros(B, dtype=torch.bool)
        step += 1
    net.eval()
    model["steps"] = step
    return net


def _fit_mixture(model, val):
    """Per-bucket mixture weight between network and n-gram, fit on held-out segments."""
    lk, fk, ln, en = [], [], [], []
    for i in range(0, len(val), 2048):
        s = val[i:i + 2048]
        lk += model["kn"].logprob(s, fk)
        a, b = _net_logprob(model, s)
        ln += a
        en += b
    ln_t = torch.tensor(ln, dtype=torch.float64)
    lk_t = torch.tensor(lk, dtype=torch.float64)
    edges = torch.quantile(torch.tensor(en, dtype=torch.float64),
                           torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)).tolist()
    bk = torch.tensor([f * NENT + _bucket(edges, e) for f, e in zip(fk, en)], dtype=torch.long)
    nb = ORDER * 3 * NENT
    grid = torch.linspace(0, 1, 51, dtype=torch.float64)
    g = grid.clamp(1e-6, 1 - 1e-6)
    ll = torch.logaddexp(g.log()[:, None] + ln_t[None], (1 - g).log()[:, None] + lk_t[None])
    gmean = ll.mean(1)
    sums = torch.zeros(len(grid), nb, dtype=torch.float64).index_add_(1, bk, ll)
    counts = torch.bincount(bk, minlength=nb)
    glob = float(grid[gmean.argmax()])
    tab = [glob] * nb
    for b in range(nb):
        if counts[b] > 0:
            tab[b] = float(grid[(sums[:, b] + 30.0 * gmean).argmax()])
    model["edges"], model["lam"] = edges, tab


# ------------------------------------------------------------- contract ----

def train(text: str):
    """Fit the n-gram and (if PyTorch is present) the LSTM within the wall-clock budget."""
    t_start = time.time()
    budget = _budget(len(text))
    chars = sorted(set(text))
    model = {"stoi": {c: i for i, c in enumerate(chars)}, "nchar": len(chars),
             "UNK": len(chars), "BOS": len(chars) + 1, "V": len(chars) + 2, "net": None}
    nval = min(VAL_CHARS, len(text) // 10) if HAVE_TORCH and len(text) > 5000 else 0
    tr, val = (text[:-nval], text[-nval:]) if nval else (text, "")
    model["kn"] = KneserNey(tr, ORDER, len(chars))
    if nval:
        model["net"] = _train_net(model, tr, t_start + 0.9 * budget - 2.0)
        _fit_mixture(model, val)
    return model


def logprob(model, seq: str):
    """One natural-log probability per character of seq: log p(seq[i] | seq[:i])."""
    if not seq:
        return []
    fk = []
    lk = model["kn"].logprob(seq, fk)
    if model["net"] is not None:
        ln, en = _net_logprob(model, seq)
        lam_tab, edges = model["lam"], model["edges"]
        lp = []
        for a, b, f, e in zip(ln, lk, fk, en):
            lam = min(max(lam_tab[f * NENT + _bucket(edges, e)], 1e-6), 1 - 1e-6)
            lp.append(_logaddexp(math.log(lam) + a, math.log1p(-lam) + b))
    else:
        lp = lk
    # uniform floor: known chars share 1/(nchar+1); an unseen char gets 1/1000 of the spare slot
    known_floor = -math.log(model["nchar"] + 1)
    unseen_floor = known_floor - math.log(1000)
    stoi = model["stoi"]
    out = []
    for c, x in zip(seq, lp):
        fl = known_floor if c in stoi else unseen_floor
        v = _logaddexp(math.log1p(-EPS) + x, math.log(EPS) + fl)
        out.append(min(v, 0.0))
    return out