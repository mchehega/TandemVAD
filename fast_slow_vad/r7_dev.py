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


def development(ds, policies, repeats=50):
    cal, rows = scores(ds, "dev")
    assert all(int(r["clip"][4:]) % 2 == 1 for r in rows)
    full, _ = history(ds, rows, "dev")
    gt = labels(ds, rows)
    ev = events(gt)
    cov = coverage_matrix(rows, ev)
    seen = coverage_matrix(rows, ev, True)
    ontime = cov & np.array([[r["stop"] <= stop for r in rows] for _, _, stop in ev])
    old = np.array([r["original"] for r in rows])
    pred = np.array([r["p"] >= 0.5 for r in full])
    normal = np.array(
        [int((gt[r["clip"]][r["start"] : r["stop"]] == 0).sum()) for r in rows]
    )
    budget = int(old.sum())
    order_list = list(orders(rows, repeats, 731))
    scale = Scale(cal)
    z = [scale(r) for r in rows]

    def summarize(active):
        sent = active & pred
        return np.array(
            [
                cov[:, active].any(1).sum(),
                seen[:, active].any(1).sum(),
                cov[:, sent].any(1).sum(),
                ontime[:, sent].any(1).sum(),
                normal[sent].sum() / normal.sum(),
            ]
        )

    results = []
    for cfg in policies:
        inputs, build = prepare(cfg, cal, rows, z, budget)
        metrics = []
        for order in order_list:
            gate = build()
            called = np.zeros(len(rows), bool)
            for i in order:
                called[i] = gate.step(*inputs[i])[0]
            assert int(called.sum()) == budget
            metrics.append(summarize(called))
        record = dict(dataset=ds, **asdict(cfg), budget=budget, events=len(ev))
        for name, v in [
            ("r6", summarize(old)),
            ("r7", metrics[0]),
            ("avg", np.mean(metrics[1:], axis=0)),
        ]:
            for metric, value in zip(
                ("covered", "shown", "detected", "timely", "far"), v, strict=True
            ):
                record[name + "_" + metric] = value
        results.append(record)
    return results


def sweep():
    OUT.mkdir(exist_ok=True, parents=True)
    for stage, configs in candidates().items():
        tables = [development(ds, configs) for ds in BUDGET]
        save_csv(OUT / (stage + ".csv"), sum(tables, []))
        merits = [
            sum(r["avg_detected"] for r in pair) for pair in zip(*tables, strict=True)
        ]
        best = configs[int(np.argmax(merits))]
        print(stage, best, max(merits))
        if stage != "joint_only":
            assert best == {"development": MOTION, "reserve_dev": RESERVE}[stage]


if __name__ == "__main__":
    sweep()
