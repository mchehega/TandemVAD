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


def schedule(keys, mode):
    train = sorted(k for k in keys if k.startswith("Train"))
    test = sorted(k for k in keys if k.startswith("Test"))
    assert len(train) >= 3
    if mode == "test":
        stream = test
    elif mode == "long":
        normal = iter(train[2:])
        events = iter(test)
        slots = uniform(len(train) - 2 + len(test), len(test))
        stream = [
            next(events) if i in slots else next(normal)
            for i in range(len(train) - 2 + len(test))
        ]
    elif mode == "normal":
        stream = train[2:]
    else:
        raise ValueError(mode)
    return train[:2], stream


def load_clip(dataset, key):
    with np.load(Path("cache") / dataset / (key + ".npz")) as z:
        x = z["x"].astype("float32")
        x /= np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        return x, z["index"], int(z["n"]), int(z["fps"])


def select_windows(rows, threshold, consecutive, cooldown):
    fired, wait, streak, last = [], 0, 0, None
    for row in rows:
        if row["clip"] != last:
            wait, streak, last = 0, 0, row["clip"]
        hit = False
        for z in row["z"]:
            streak = streak + 1 if z > threshold else 0
            hit |= streak >= consecutive
        called = hit and wait == 0
        fired.append(called)
        wait = cooldown if called else max(0, wait - 1)
    return np.array(fired, dtype=bool)


def run(
    dataset,
    keys,
    mode,
    cfg,
    judge=None,
    write=False,
    *,
    include_maps=False,
    route_window=None,
):
    if write and judge is None:
        raise ValueError("writeback needs real VLM probabilities")
    init, stream = schedule(keys, mode)
    stats, rows = Running(), []
    bank = None
    for clip in init + stream:
        x, index, length, fps = load_clip(dataset, clip)
        if bank is None:
            bank = Bank(x[:16], cfg.capacity)
            start = 16
        else:
            start = 0
        if clip == stream[0]:
            warm_mu = stats.mu
            warm_sd = max(1e-5, np.sqrt(stats.m2 / max(1, stats.n - 1)))
        prev = None
        recent = deque(maxlen=cfg.smooth)
        wait = streak = 0
        for a, b in [(start, len(x))] if clip in init else chunks(len(x)):
            tic = perf_counter()
            scores, zs = [], []
            hit = False
            for frame in x[a:b]:
                recent.append(bank.score(frame, prev, cfg))
                prev = frame
                s = sum(recent) / len(recent)
                z = stats.step(s)
                if cfg.cap and clip not in init:  # 取两种阈值中较低的一个
                    z = max(z, float((s - warm_mu) / warm_sd))
                scores.append(s)
                zs.append(z)
                streak = streak + 1 if z > cfg.threshold else 0
                hit |= streak >= cfg.consecutive
            if clip in init:
                continue
            called = hit and wait == 0
            wait = cfg.cooldown if called else max(0, wait - 1)
            row = dict(
                clip=clip,
                a=a,
                b=b,
                fps=fps,
                start=int(index[a]),
                stop=int(index[b]) if b < len(index) else length,
                indices=index[a:b].tolist(),
                visual=index[selected(a, b)].tolist(),
                scores=scores,
                z=zs,
                called=called,
                ms=(perf_counter() - tic) * 1000.0,
                p=None,
                written=False,
                size=bank.size,
            )
            if route_window is not None:
                row["original"] = called  # 原触发器独立计算冷却时间
                called = row["called"] = bool(route_window(row, x[a:b]))
            if called and judge is not None:
                if include_maps:
                    maps = np.stack(  # 用回写前的样本库打分
                        [
                            bank.patch_scores(x[i], x[i - 1] if i else None, cfg)
                            for i in selected(a, b)
                        ]
                    )
                    row["p"] = judge(dataset, row, maps)
                else:
                    row["p"] = judge(dataset, row)
                if write and row["p"] < cfg.normal_gate:
                    bank.push(x[selected(a, b)])
                    row["written"] = True
            rows.append(row)
    return rows


def rescore(dataset, rows, calls, judge):
    out = []
    for i, r in enumerate(rows):
        r = dict(r, called=i in calls, written=False, p=None)
        if r["called"]:
            r["p"] = judge(dataset, r)
        out.append(r)
    return out
