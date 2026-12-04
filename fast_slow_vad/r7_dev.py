from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

import r7_pilot as pilot
from metrics import save_csv
from paper_eval import history
from pilot import coverage_matrix, events, labels
from r7_route import (
    MOTION,
    RESERVE,
    Gate,
    Policy,
    Reserve,
    ReservePolicy,
    Scale,
    priority,
)
from routing import BUDGET, scores

OUT = Path("results/r7")


def orders(rows, repeats, seed):
    clips = np.array([r["clip"] for r in rows])
    blocks = [np.flatnonzero(clips == c) for c in dict.fromkeys(clips)]
    rng = np.random.default_rng(seed)
    yield np.arange(len(rows))
    for _ in range(repeats):
        yield np.concatenate([blocks[j] for j in rng.permutation(len(blocks))])


def candidates():
    return {
        "joint_only": [
            pilot.Policy(*x)
            for x in product(
                ("mean", "peak", "second"), (0.9, 0.95, 0.975), (2, 3, 4), (0.2, 0.4)
            )
        ],
        "development": [
            Policy(*x)
            for x in product(
                ("mean", "peak", "second", "original"),
                (0.0, 0.5, 0.75, 1.0),
                (2, 3, 4),
                (0.25, 0.5),
            )
        ],
        "reserve_dev": [
            ReservePolicy(*v)
            for v in product((0.5, 0.75, 1.0), (1.0, 1.25, 1.5), (1, 2, 3))
        ],
    }


def prepare(cfg, cal, rows, z, budget):
    n = len(rows)
    if isinstance(cfg, pilot.Policy):
        base = pilot.threshold(
            [pilot.priority(r["r4_joint"], cfg.pool) for r in cal], cfg.quantile
        )
        inputs = [(r["clip"], pilot.priority(r["r4_joint"], cfg.pool)) for r in rows]

        def build():
            return pilot.Gate(cfg, base, n, budget)
    elif isinstance(cfg, Policy):
        inputs = [(r["clip"], priority(v, cfg)) for r, v in zip(rows, z, strict=True)]

        def build():
            return Gate(cfg, n, budget)
    else:
        inputs = [
            (r["clip"], r["original"], priority(v, MOTION), v[3], v[1])
            for r, v in zip(rows, z, strict=True)
        ]

        def build():
            return Reserve(cfg, n, budget)

    return inputs, build
