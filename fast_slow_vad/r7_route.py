from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Policy:
    pool: str
    motion: float
    cooldown: int
    gain: float


def features(row):
    x = row["r4_joint"]
    return [
        max(x),
        np.mean(x),
        np.partition(x, -2)[-2],
        max(row["change"]),
        max(row["r1_route"]),
    ]


class Scale:
    def __init__(self, normal):
        ref = np.array([features(r) for r in normal], float)
        self.center, self.high = np.quantile(ref, [0.5, 0.95], axis=0)
        if not np.isfinite(ref).all() or np.any(self.high <= self.center):
            raise ValueError("invalid calibration")

    def __call__(self, row):
        feat = np.array(features(row))
        z = (feat - self.center) / (self.high - self.center)
        if not np.isfinite(z).all():
            raise ValueError("invalid score")
        return z


def priority(z, cfg):
    appearance = z[{"peak": 0, "mean": 1, "second": 2, "original": 4}[cfg.pool]]
    return float((1 - cfg.motion) * appearance + cfg.motion * z[3])


class Gate:
    def __init__(self, policy, n, budget):
        if not 0 <= budget <= n or n < 1 or policy.cooldown < 0 or policy.gain < 0:
            raise ValueError("invalid budget or policy")
        self.cfg = policy
        self.n, self.budget = n, budget
        self.used = self.i = 0
        self.prev_clip = None
        self.wait = 0
        self.prev = -float("inf")

    def step(self, clip, score):
        if self.i >= self.n or not isfinite(score):
            raise ValueError("invalid score or stream length")
        if clip != self.prev_clip:
            self.wait = 0
            self.prev = -float("inf")
            self.prev_clip = clip
        excess = self.used - self.i * self.budget / self.n
        cut = 1 + self.cfg.gain * excess
        ready = not self.wait or (self.prev < 0.5 and score >= 1.0)
        must = self.budget - self.used == self.n - self.i
        fire = self.used < self.budget and (must or (ready and score >= cut))
        if fire:
            self.used += 1
            self.wait = self.cfg.cooldown
        else:
            self.wait = max(0, self.wait - 1)
        self.prev = score
        self.i += 1
        return fire, cut, must, ready


def route(policy, normal, stream, budget):
    scale = Scale(normal)
    gate = Gate(policy, len(stream), budget)
    records = []
    for row in stream:
        z = scale(row)
        score = priority(z, policy)
        fire, cut, must, ready = gate.step(row["clip"], score)
        records.append(
            dict(
                clip=row["clip"],
                start=row["start"],
                stop=row["stop"],
                score=score,
                cut=cut,
                ready=bool(ready),
                forced=bool(must),
                called=bool(fire),
            )
        )
    assert gate.used == budget
    return records


MOTION = Policy("original", 0.75, 3, 0.25)


@dataclass(frozen=True)
class ReservePolicy:
    weak: float
    strong: float
    gap: int


class Reserve:
    def __init__(self, policy, n, budget):
        if not 0 <= budget <= n or policy.gap < 0 or policy.weak > policy.strong:
            raise ValueError("invalid budget or policy")
        self.cfg = policy
        self.prev_clip = None
        self.i = self.used = self.earned = self.wait = 0
        self.n, self.budget = n, budget

    def step(self, clip, anchor, score, motion, joint):
        if self.i >= self.n or not all(isfinite(v) for v in (score, motion, joint)):
            raise ValueError("invalid stream")
        if clip != self.prev_clip:
            self.wait = 0
            self.prev_clip = clip
        self.earned += int(anchor)
        weak = score < self.cfg.weak and joint < 1.0
        ready = not self.wait
        must = self.budget - self.used == self.n - self.i
        if self.used >= self.budget:
            reason = "limit"
        elif anchor and not weak:  # 强候选不受补选间隔限制
            reason = "retain"
        elif ready and self.used < self.earned and motion >= self.cfg.strong:
            reason = "motion"
        elif must:
            reason = "deadline"
        elif anchor:
            reason = "defer"
        else:
            reason = "skip"
        fire = reason in ("retain", "motion", "deadline")
        if fire:
            self.used += 1
            self.wait = self.cfg.gap
        else:
            self.wait = max(0, self.wait - 1)
        self.i += 1
        return fire, reason, self.earned - self.used


def reserve_route(cfg, normal, rows, budget):
    gate = Reserve(cfg, len(rows), budget)
    scale = Scale(normal)
    records = []
    for r in rows:
        z = scale(r)
        score = priority(z, MOTION)
        fire, reason, credit = gate.step(r["clip"], r["original"], score, z[3], z[1])
        records.append(
            dict(
                clip=r["clip"],
                start=r["start"],
                stop=r["stop"],
                score=score,
                motion=z[3],
                joint=z[1],
                credit=credit,
                reason=reason,
                called=fire,
            )
        )
    assert gate.used == budget
    return records


RESERVE = ReservePolicy(0.75, 1.5, 1)
