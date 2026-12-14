import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    if not 2 <= k <= n_samples:
        raise ValueError(f"k must be between 2 and n_samples ({n_samples}), got {k}")

    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)  # uses the global RNG, so np.random.seed() applies

    fold_sizes = np.full(k, n_samples // k)
    fold_sizes[: n_samples % k] += 1

    folds = []
    start = 0
    for size in fold_sizes:
        stop = start + size
        test = indices[start:stop]
        train = np.concatenate([indices[:start], indices[stop:]])
        folds.append((train.tolist(), test.tolist()))
        start = stop

    return folds