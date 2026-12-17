import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1])
sys.path.insert(0, str(R))
out = {}
from fast import select_windows, uniform
from r7_route import RESERVE, Reserve

for ds, n0 in (("ped2", 22), ("avenue", 40)):
    fr = json.loads((R / "results" / ds / "test_cap/fast.json").read_text())["rows"]
    full = json.loads((R / "results/vlm_all" / ds / "history.json").read_text())
    win = [
        r
        for r in csv.DictReader(open(R / "results/r7/windows.csv"))
        if r["dataset"] == ds
    ]
    for a, b, c in zip(fr, full, win, strict=True):
        assert (
            (a["clip"], a["start"], a["stop"])
            == (b["clip"], b["start"], b["stop"])
            == (c["clip"], int(c["start"]), int(c["stop"]))
        )
    N = len(win)
    size = np.array([r["stop"] - r["start"] for r in full])
    bad = np.array([int(w["abnormal_frames"]) for w in win])
    yes = np.array([r["p"] for r in full]) >= 0.5
    f = lambda m: (
        100 * bad[m & yes].sum() / bad.sum(),
        100 * (size - bad)[m & yes].sum() / (size - bad).sum(),
    )

    def ours(anchor):
        g = Reserve(RESERVE, N, int(anchor.sum()))
        return np.array(
            [
                g.step(
                    w["clip"],
                    bool(a),
                    float(w["score"]),
                    float(w["motion"]),
                    float(w["joint"]),
                )[0]
                for w, a in zip(win, anchor)
            ]
        )

    ref = select_windows(fr, 1.0, 2, 4)
    assert (ref == np.array([r["called"] for r in fr])).all() and ref.sum() == n0
    assert (ref == np.array([w["r6_called"] == "1" for w in win])).all() and (
        ours(ref) == np.array([w["r7_called"] == "1" for w in win])
    ).all()
    print(ds, "operating point reproduced")
    seen = {}
    for tau in np.round(np.arange(-3, 8.001, 0.02), 2):
        a = select_windows(fr, tau, 2, 4)
        k = int(a.sum())
        if k:
            seen.setdefault((k, a.tobytes()), (tau, a))
    rows = []
    for (k, _), (tau, a) in seen.items():
        o = ours(a)
        assert o.sum() == k
        base = np.array(sorted(uniform(N, k)))
        u = []
        for s in range(N):
            m = np.zeros(N, bool)
            m[(base + s) % N] = True
            u.append(f(m))
        rows.append(
            dict(
                tau=float(tau),
                calls=k,
                base=f(a),
                ours=f(o),
                uniform=tuple(np.mean(u, 0)),
                same=bool((a == o).all()),
            )
        )
    rows.sort(key=lambda r: (r["calls"], r["tau"]))
    out[ds] = rows
    for r in rows:
        print(
            r["calls"],
            r["tau"],
            "base %.2f/%.2f" % r["base"],
            "ours %.2f/%.2f" % r["ours"],
            "uni %.2f/%.2f" % r["uniform"],
            "=" if r["same"] else "",
        )
Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
