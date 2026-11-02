import numpy as np


def sample_indices(n, fps):
    return np.arange(0, n, fps / 2).astype(int)
