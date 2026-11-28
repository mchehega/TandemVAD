from dataclasses import dataclass
from math import exp, isfinite

import numpy as np


@dataclass(frozen=True)
class Policy:
    pool: str
    quantile: float
    cooldown: int
    gain: float


def priority(samples, pool):
    x = np.asarray(samples)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("invalid joint samples")
    if pool == "mean":
        return float(x.mean())
    if pool == "peak":
        return float(x.max())
    if pool == "second":
        return float(np.partition(x, -2)[-2])
    raise ValueError(pool)


def threshold(normal, q):
    if not 0 < q < 1 or not len(normal):
        raise ValueError("invalid calibration")
    ans = float(np.quantile(normal, q))
    if ans <= 0 or not isfinite(ans):
        raise ValueError("invalid normal score")
    return ans
