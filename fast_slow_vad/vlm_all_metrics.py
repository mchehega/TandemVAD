import json
from pathlib import Path

import numpy as np

from context_infer import CACHE, SCENES
from context_metrics import OLD, checked_entry, read, sweep
from fast import uniform
from metrics import evaluate, save_csv
from pilot import coverage_matrix, events, labels
from slow import COMMON, CONTEXT, QUESTION
from vlm_all import OUT, VARIANTS

KEYS = ("clip", "a", "b", "fps", "start", "stop", "indices", "visual")


def subset(full, keep):
    if not keep <= set(range(len(full))):
        raise ValueError("bad window index")
    result = []
    for i, r in enumerate(full):
        if not r["called"] or r["p"] is None or r["written"]:
            raise ValueError("incomplete full-window trace")
        row = dict(r)
        if i not in keep:
            row.update(called=False, p=None)
            row.pop("vlm_id")
        result.append(row)
    return result


def check_match(rows, prior):
    for x, y in zip(rows, prior, strict=True):
        if not all(x[k] == y[k] for k in KEYS + ("called", "p")) or x.get(
            "vlm_id"
        ) != y.get("vlm_id"):
            raise ValueError(f"prior predictions differ on {x['clip']} {x['start']}")


def uniform_offsets(ds, variant, rows, y, indices):
    intervals = events(y)
    coverage = coverage_matrix(rows, intervals)
    normal = np.array(
        [int((y[r["clip"]][r["start"] : r["stop"]] == 0).sum()) for r in rows]
    )
    fired = np.array([r["p"] >= 0.5 for r in rows])
    original = np.array(sorted(indices))
    results = []
    for shift in range(len(rows)):
        idx = (original + shift) % len(rows)
        positive = idx[fired[idx]]
        detected = int(coverage[:, positive].any(1).sum())
        fp = int(normal[positive].sum())
        results.append(
            dict(
                dataset=ds,
                input=variant,
                shift=shift,
                calls=len(idx),
                detected=detected,
                event_recall=detected / len(intervals),
                false_alarm_frames=fp,
                far=fp / int(normal.sum()),
            )
        )
    return results
