import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1])
out = {}
sys.path.insert(0, str(R))
from fast import uniform

for ds, n in (("ped2", 22), ("avenue", 40)):
    rows = json.loads((R / "results/vlm_all" / ds / "history.json").read_text())
    win = [
        r
        for r in csv.DictReader(open(R / "results/r7/windows.csv"))
        if r["dataset"] == ds
    ]
    size = np.array([r["stop"] - r["start"] for r in rows])
    bad = np.array([int(w["abnormal_frames"]) for w in win])
    yes = np.array([r["p"] for r in rows]) >= 0.5

    def f(m):
        return dict(
            calls=int(m.sum()),
            recall=100 * bad[m & yes].sum() / bad.sum(),
            far=100 * (size - bad)[m & yes].sum() / (size - bad).sum(),
        )

    o = {
        k: f(np.array([w[c + "_called"] == "1" for w in win]))
        for k, c in (("no_schedule", "r6"), ("weighted", "motion"), ("ours", "r7"))
    }
    o["all"] = f(np.ones(len(rows), bool))
    base = np.array(sorted(uniform(len(rows), n)))
    u = []
    for s in range(len(rows)):
        m = np.zeros(len(rows), bool)
        m[(base + s) % len(rows)] = True
        u.append(f(m))
    o["uniform"] = {k: float(np.mean([x[k] for x in u])) for k in u[0]}
    out[ds] = {k: {a: round(float(b), 2) for a, b in v.items()} for k, v in o.items()}
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
print(out)
