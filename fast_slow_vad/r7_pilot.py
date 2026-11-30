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


class Gate:
    def __init__(self, policy, base, n, budget):
        if not 0 <= budget <= n or n < 1 or policy.cooldown < 0 or policy.gain < 0:
            raise ValueError("invalid budget or policy")
        if not isfinite(base) or base <= 0:
            raise ValueError("invalid threshold")
        self.cfg, self.base = policy, base
        self.n, self.budget = n, budget
        self.used = self.i = 0
        self.prev_clip = None
        self.wait = 0
        self.last_score = 0.0

    def step(self, clip, score):
        if self.i >= self.n or score < 0 or not isfinite(score):
            raise ValueError("invalid score or stream length")
        if clip != self.prev_clip:
            self.wait = 0
            self.prev_clip = clip
        if self.wait and score < self.last_score * 0.5:
            self.wait = 0
        ready = not self.wait or score >= 2 * self.last_score
        excess = self.used - self.i * self.budget / self.n
        cut = self.base * exp(max(-2.0, min(2.0, self.cfg.gain * excess)))
        must = self.budget - self.used == self.n - self.i
        fire = self.used < self.budget and (must or (ready and score >= cut))
        if fire:
            self.used += 1
            self.wait = self.cfg.cooldown
            self.last_score = score
        else:
            self.wait = max(0, self.wait - 1)
        self.i += 1
        return fire, cut, must, ready
