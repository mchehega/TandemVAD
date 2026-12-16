import json
import math
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1])
L = Path(sys.argv[2])
out = {}
for ds in ("ped2", "avenue"):
    votes = json.loads((L / ds / "votes.json").read_text())
    mot = json.loads((L / ds / "motion.json").read_text())
    fps = mot["fps"]
    D = {c: np.array(x["independent"], bool) for c, x in mot["videos"].items()}
    ev = [
        (e["clip"], e["begin"], e["stop"])
        for e in json.loads((L / "metrics.json").read_text())[ds]["details"]
    ]
    full = json.loads((R / "results/vlm_all" / ds / "history.json").read_text())
    p = np.array([f["p"] for f in full])
    med = float(np.median([v["review_ms"] for v in votes if v["called"]]))
    mc = np.full(len(votes), med)
    lp = np.array([v["p"] if v["called"] else np.nan for v in votes])
    lm = np.array([v.get("review_ms", np.nan) for v in votes])
    sched = {
        "base": np.array([v["original"] for v in votes]),
        "sg": np.array([v["called"] for v in votes]),
        "full": np.ones(len(votes), bool),
    }
    truth = {c: np.zeros(len(d), bool) for c, d in D.items()}
    for c, a, b in ev:
        truth[c][a:b] = True
    P = sum(t.sum() for t in truth.values())
    N = sum((~t).sum() for t in truth.values())

    def run(mask, pp, ms, motion, gate):
        A = {c: (D[c].copy() if motion else np.zeros(len(D[c]), bool)) for c in D}
        last = {}
        n = 0
        for i, v in enumerate(votes):
            c = v["clip"]
            if (
                not mask[i]
                or (gate == "end" and D[c][v["stop"] - 1])
                or (gate == "any" and D[c][v["start"] : v["stop"]].any())
            ):
                continue
            n += 1
            t = max(last.get(c, 0), v["stop"]) + math.ceil(ms[i] * fps / 1000)
            last[c] = t
            if pp[i] >= 0.5:
                A[c][t : t + fps] = True
        dl = [
            int(np.argmax(A[c][a:b])) / fps if A[c][a:b].any() else None
            for c, a, b in ev
        ]
        h = [x for x in dl if x is not None]
        tp = sum((A[c] & truth[c]).sum() for c in A)
        fp = sum((A[c] & ~truth[c]).sum() for c in A)
        return dict(
            calls=n,
            hits=len(h),
            by2=sum(x <= 2 for x in h),
            median=round(float(np.median(h)), 2),
            recall=round(100 * tp / P, 2),
            far=round(100 * fp / N, 2),
            onset=dl,
        )

    rows = {"motion": run(sched["sg"] & False, p, mc, 1, None)}
    for g, (m, gate) in {
        "sem": (0, None),
        "full": (1, None),
        "gate_end": (1, "end"),
        "gate_any": (1, "any"),
    }.items():
        rows["live/" + g] = run(sched["sg"], lp, lm, m, gate)
        for s in sched:
            rows[f"cache/{s}/{g}"] = run(sched[s], p, mc, m, gate)
    out[ds] = dict(median_ms=med, rows=rows)
    for k, r in rows.items():
        print(ds, f"{k:22s}", {a: b for a, b in r.items() if a != "onset"})
    same = lambda a, b: rows[a]["onset"] == rows[b]["onset"]
    print(
        ds,
        "onset unchanged:",
        {g: same("live/full", "live/" + g) for g in ("gate_end", "gate_any")},
        {
            (s, g): same(f"cache/{s}/full", f"cache/{s}/{g}")
            for s in sched
            for g in ("gate_end", "gate_any")
        },
    )
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
v = json.loads((L / "avenue/votes.json").read_text())
print(
    [
        (x["start"], x["stop"], x["called"], x["p"], x.get("review_ms"))
        for x in v
        if x["clip"] == "Test021"
    ]
)
for c in ("Test010", "Test012"):
    print(
        c,
        [
            (
                x["start"],
                x["stop"],
                x["reason"],
                x["called"],
                x["skip"],
                x["p"] and round(x["p"], 3),
            )
            for x in json.loads((L / "ped2/votes.json").read_text())
            if x["clip"] == c
        ],
    )
print(
    "Test006",
    [
        (x["start"], x["stop"], x["reason"], x["p"] and round(x["p"], 4))
        for x in v
        if x["clip"] == "Test006" and (x["called"] or x["reason"] == "defer")
    ],
)
m = json.loads((L / "avenue/motion.json").read_text())["videos"]["Test006"]
print("mot frames", [i for i, b in enumerate(m["independent"]) if b][:60])
