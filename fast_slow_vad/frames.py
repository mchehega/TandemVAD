import numpy as np


def sample_indices(n, fps):
    idx = np.arange(0, n, fps / 2).astype(int)
    if len(idx) < 4:
        if n < 4:
            raise ValueError("at least four frames required")
        return np.linspace(0, n - 1, 4).astype(int)
    return idx
