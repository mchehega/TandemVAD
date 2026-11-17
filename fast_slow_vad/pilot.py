import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fast import Policy, run, select_windows, uniform


def labels(dataset, rows, kind="gt"):
    keys = dict.fromkeys(r["clip"] for r in rows)
    return {k: np.load(Path("data") / dataset / f"{k}_{kind}.npy") for k in keys}


def events(y):
    return [
        (k, int(a), int(b))
        for k, v in y.items()
        for a, b in np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0])).reshape(-1, 2)
    ]


def coverage_matrix(rows, ev, seen=False):
    return np.asarray(
        [
            [
                k == r["clip"]
                and (
                    any(a <= t < b for t in r["visual"])
                    if seen
                    else r["start"] < b and r["stop"] > a
                )
                for r in rows
            ]
            for k, a, b in ev
        ],
        bool,
    ).reshape(len(ev), len(rows))


def counts(calls, cov, seen):
    return dict(
        calls=int(calls.sum()),
        rate=float(calls.mean()),
        events=len(cov),
        hits=int(cov[:, calls].any(1).sum()),
        sampled_hits=int(seen[:, calls].any(1).sum()),
    )


def pilot(dataset, mode, policy=Policy(), tag="", scores_only=False):
    dst = Path("results") / dataset / (mode + tag)
    dst.mkdir(parents=True, exist_ok=True)
    if scores_only:
        previous = json.loads((dst / "fast.json").read_text())
        if previous["policy"] != asdict(policy):
            raise ValueError("the cached policy differs from the current configuration")
        rows = previous["rows"]
    else:
        keys = json.loads((Path("cache") / dataset / "features.json").read_text())[
            "clips"
        ]
        rows = run(dataset, keys, mode, policy)
        (dst / "fast.json").write_text(
            json.dumps(dict(policy=asdict(policy), rows=rows), indent=1) + "\n"
        )
    y = labels(dataset, rows)
    ev = events(y)
    cov, seen = coverage_matrix(rows, ev), coverage_matrix(rows, ev, True)
    fire = np.array([r["called"] for r in rows])
    assert np.array_equal(
        fire,
        select_windows(rows, policy.threshold, policy.consecutive, policy.cooldown),
    )
    points = uniform(len(rows), int(fire.sum()))
    eq = np.array([i in points for i in range(len(rows))])
    print(
        dataset,
        mode + tag,
        "frames",
        sum(map(len, y.values())),
        "positives",
        sum(int(v.sum()) for v in y.values()),
        "windows",
        len(rows),
        "fixed",
        counts(fire, cov, seen),
        "uniform",
        counts(eq, cov, seen),
        flush=True,
    )
    grid = []
    for m in [2, 3, 4]:
        for cooldown in [0, 1, 2, 3, 4]:
            for threshold in range(0, 61):
                mask = select_windows(rows, threshold / 20, m, cooldown)
                grid.append(
                    dict(
                        threshold=threshold / 20,
                        consecutive=m,
                        cooldown=cooldown,
                        **counts(mask, cov, seen),
                    )
                )
    with (dst / "sweep.csv").open("w") as file:
        w = csv.DictWriter(file, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    eligible = [r for r in grid if 0.15 <= r["rate"] <= 0.25]
    if eligible:
        print(
            "exploratory upper bound in grid",
            max(eligible, key=lambda r: (r["hits"], r["sampled_hits"], -r["calls"])),
        )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("dataset")
    args.add_argument("--modes", nargs="+", default=["test", "long", "normal"])
    args.add_argument(
        "--scores-only",
        action="store_true",
        help="sweep previously computed fast scores without models",
    )
    a = args.parse_args()
    for m in a.modes:
        pilot(a.dataset, m, scores_only=a.scores_only)
        pilot(a.dataset, m, Policy(cooldown=4, cap=True), "_cap", a.scores_only)
