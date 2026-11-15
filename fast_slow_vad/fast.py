from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class Policy:
    top: int = 10
    motion: float = 0.2
    smooth: int = 3
    consecutive: int = 2
    threshold: float = 1.0
    cooldown: int = 1
    normal_gate: float = 0.15
    capacity: int = 50
    cap: bool = False


class Running:
    def __init__(self):
        self.n = 0
        self.mu = self.m2 = 0.0

    def step(self, score):
        sd = np.sqrt(self.m2 / max(1, self.n - 1))  # 仅用历史帧估计波动
        z = (score - self.mu) / max(1e-5, sd) if self.n >= 4 else 0.0
        self.n += 1
        delta = score - self.mu
        self.mu += delta / self.n
        self.m2 += delta * (score - self.mu)
        return float(z)


class Bank:
    def __init__(self, seed, capacity):
        seed = np.asarray(seed, dtype=np.float32)
        if capacity < 1 or seed.ndim != 3 or not len(seed):
            raise ValueError(
                "expected nonempty [frames, patches, channels] seed and positive capacity"
            )
        self.data = np.empty((capacity, *seed.shape[1:]), np.float32)
        self.head = self.size = 0
        self.push(seed)

    def push(self, samples):
        for item in samples:
            self.data[self.head] = item
            self.head = (self.head + 1) % len(self.data)
            self.size = min(self.size + 1, len(self.data))

    def patch_scores(self, x, prev, cfg):
        sim = np.einsum(
            "kpd,pd->kp", self.data[: self.size], x, optimize=False
        )  # 只比较同一位置的图块
        novelty = np.maximum(0.0, 1 - sim.max(axis=0))
        if prev is not None:
            diff = np.maximum(0.0, 1 - np.einsum("pd,pd->p", prev, x))
            novelty += cfg.motion * diff
        return novelty

    def score(self, x, prev, cfg):
        novelty = self.patch_scores(x, prev, cfg)
        return float(np.partition(novelty, -cfg.top)[-cfg.top :].mean())


def chunks(n):  # 不足四帧时并入前一窗
    if n < 4:
        raise ValueError("need at least four input frames")
    starts = list(range(0, n - 3, 4))
    return list(zip(starts, starts[1:] + [n]))


def selected(a, b):
    return np.rint(np.linspace(a, b - 1, 4)).astype(int)


def uniform(n, budget):
    if not 0 <= budget <= n:
        raise ValueError("invalid budget")
    return (
        set(((np.arange(budget) + 0.5) * n / budget).astype(int)) if budget else set()
    )
