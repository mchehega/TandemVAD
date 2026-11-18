import hashlib
import json
from pathlib import Path

import numpy as np

from context_infer import CACHE, OUT, SCENES, STREAMS
from metrics import evaluate, save_csv
from pilot import coverage_matrix, events, labels

OLD = Path("cache/vlm")
IMAGE_NAMES = {
    "both": ["history", "current", "detail"],
    "region": ["current", "detail"],
    "history": ["history", "current"],
    "plain": ["current"],
}


def read(path):
    return json.loads(path.read_text())


def alarm(row):
    return (row["p"] or 0) >= 0.5


def checked_entry(ds, name, row, root):
    key = row["vlm_id"]
    e = read(root / (key + ".json"))
    m = e["meta"]
    assert (
        m["dataset"] == ds and m["clip"] == row["clip"] and m["visual"] == row["visual"]
    )
    assert hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest() == key
    assert e["ids"] == [9454, 2753] and m["precision"] == "bf16"
    yes, no = e["logits"]
    assert abs(1 / (1 + np.exp(no - yes)) - row["p"]) < 2e-7
    assert e["p"] == row["p"]
    if root == CACHE:
        expected = "both" if name == "online" else name
        names = IMAGE_NAMES[expected]
        assert m["variant"] == expected and list(m["images"]) == names
        assert (
            sum(x["type"] == "image" for x in m["content"])
            == len(e["grid_thw"])
            == len(names)
        )
        if "history" in names:
            assert (
                m["reference"]["clip"] == "Train001"
                and len(set(m["reference"]["visual"])) == 4
            )
        if "detail" in names:
            assert len(m["change"]) == 4 and m["box"] == row["box"]
            x, y, right, bottom = row["box"]
            w, h = m["images"]["current"]["size"]
            assert 0 <= x < right <= w // 2 and 0 <= y < bottom <= h // 2
    return e


def sweep(ds, stream, method, rows, y, limit):
    p = np.array([r["p"] if r["called"] else -1 for r in rows])
    normal = np.array(
        [int((y[r["clip"]][r["start"] : r["stop"]] == 0).sum()) for r in rows]
    )
    ev = events(y)
    cov = coverage_matrix(rows, ev)
    out = []
    for t in sorted(
        set(p[p >= 0]) | {0.01, 0.05, 0.15, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0},
        reverse=True,
    ):
        act = p >= t
        hits = int(cov[:, act].any(axis=1).sum())
        fp = int(normal[act].sum())
        out.append(
            dict(
                dataset=ds,
                stream=stream,
                method=method,
                threshold=float(t),
                alarms=int(act.sum()),
                detected=hits,
                events=len(ev),
                event_recall=hits / len(ev) if ev else None,
                false_alarm_frames=fp,
                far=fp / int(normal.sum()),
                within_old_fp=fp <= limit,
            )
        )
    return out
