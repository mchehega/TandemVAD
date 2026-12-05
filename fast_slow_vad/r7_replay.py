import json
from pathlib import Path

import numpy as np

from context_infer import ContextJudge
from fast import Policy, load_clip, run
from joint_fast import joint_score
from paper_scores import CAL, SEED
from r7_route import MOTION, RESERVE, Reserve, Scale, priority
from routing import BUDGET
from slow import Judge

OUT = Path("results/r7")


class Features:
    def __init__(self, refs):
        self.refs = refs
        self.prev = None
        self.clip = None

    def __call__(self, row, block):
        if row["clip"] != self.clip:
            self.prev = None
            self.clip = row["clip"]
        joint, change = [], []
        for x in block:
            joint.append(joint_score(x, self.prev, self.refs)[0])
            if self.prev is None:
                change.append(0.0)
            else:
                delta = np.maximum(0, 1 - np.einsum("pd,pd->p", x, self.prev))
                change.append(float(np.partition(delta, -10)[-10:].mean()))
            self.prev = x
        row.update(r1_route=row["scores"], r4_joint=joint, change=change)
        return False


class Router:
    def __init__(self, refs, cal, n, budget):
        self.features = Features(refs)
        self.scale = Scale(cal)
        self.gate = Reserve(RESERVE, n, budget)
        self.sigma = float(np.std(np.concatenate([r["r4_joint"] for r in cal])))

    def __call__(self, row, block):
        self.features(row, block)
        z = self.scale(row)
        score = priority(z, MOTION)
        called, reason, credit = self.gate.step(
            row["clip"], row["original"], score, z[3], z[1]
        )
        row.update(priority=score, reason=reason, credit=credit)
        return called


def replay(ds):
    budget, n = BUDGET[ds]
    keys = json.loads((Path("cache") / ds / "features.json").read_text())["clips"]
    refs = np.concatenate([load_clip(ds, k)[0][:24] for k in SEED])
    cfg = Policy(cap=True, cooldown=4)
    normal = run(ds, SEED + CAL, "normal", cfg, route_window=Features(refs))
    router = Router(refs, normal, n, budget)
    judge = ContextJudge(Judge(cache_only=True), "history", None)
    rows = run(
        ds, keys, "test", cfg, judge=lambda d, r: judge(d, r, None), route_window=router
    )
    assert router.gate.i == n and judge.model.fresh == 0 and judge.model.hits == budget
    for r in rows:
        r.pop("ms")
        r.pop("r1_route")
        vote = (2 * r["p"] - 1) * router.sigma if r["called"] else 0.0
        r["fused"] = (np.asarray(r["r4_joint"]) + vote).tolist()
        r["alarm"] = (r["p"] or 0.0) >= 0.5
    OUT.mkdir(exist_ok=True, parents=True)
    target = OUT / f"{ds}_replay.json"
    target.write_text(
        json.dumps(dict(scale=router.sigma, rows=rows), indent=1, allow_nan=False)
        + "\n"
    )
    print(
        ds,
        len(rows),
        judge.model.hits,
        "verified calls",
        sum(w["alarm"] for w in rows),
        "alarms",
        flush=True,
    )


if __name__ == "__main__":
    for dataset in BUDGET:
        replay(dataset)
