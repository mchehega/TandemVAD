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
