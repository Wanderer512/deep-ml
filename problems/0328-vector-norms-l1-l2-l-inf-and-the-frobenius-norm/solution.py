import numpy as np

def compute_norm(arr: np.ndarray, norm_type: str) -> float:
    arr = np.asarray(arr)

    if norm_type == 'l1':
        return float(np.sum(np.abs(arr)))
    elif norm_type == 'l2':
        return float(np.sqrt(np.sum(arr ** 2)))      # same as np.linalg.norm(arr) here
    elif norm_type == 'linf':
        return float(np.max(np.abs(arr)))
    elif norm_type == 'frobenius':
        if arr.ndim != 2:
            raise ValueError(f"Frobenius norm requires a 2D array, got {arr.ndim}D")
        return float(np.linalg.norm(arr, 'fro'))
    else:
        raise ValueError(f"Unknown norm_type: {norm_type!r}")