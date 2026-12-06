import csv
import json
from pathlib import Path

import numpy as np

from metrics import save_csv
from paired_auc import auc_draws
from paper_eval import detail, history
from pilot import coverage_matrix, labels
from pilot import events as intervals_for
from r7_dev import orders
from r7_route import MOTION, RESERVE, Reserve, reserve_route, route
from routing import BUDGET, ROOT, scores
from vlm_all_metrics import KEYS, subset

OUT = Path("results/r7")


def intervals(ds, truth, results):
    n = len(truth)
    draws = np.random.default_rng(731).multinomial(n, np.full(n, 1 / n), size=2000)
    counts = np.vstack([np.ones(n, int), draws])

    def draws_for(name):
        s, ev, win, dense = results[name]
        normal = np.array([np.count_nonzero(y == 0) for y in truth.values()])
        false = np.array([sum(r["fp"] for r in win if r["clip"] == c) for c in truth])
        detected = np.array(
            [sum(r["alarmed"] for r in ev if r["clip"] == c) for c in truth]
        )
        total = np.array([sum(r["clip"] == c for r in ev) for c in truth])
        denom = counts @ normal
        eligible = denom > 0
        output = dict(
            auc=auc_draws(dense["fused"], truth, counts),
            event_recall=(counts @ detected) / (counts @ total),
            far=(counts @ false)[eligible] / denom[eligible],
        )
        for k, v in output.items():
            np.testing.assert_allclose(
                v[0], s["fused_auc" if k == "auc" else k], atol=1e-12
            )
        return output

    old = draws_for("r6")
    for name in ("motion", "r7"):
        for metric, x in draws_for(name).items():
            delta = x - old[metric]
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            yield dict(
                dataset=ds,
                method=name,
                metric=metric,
                delta=delta[0],
                low=lo,
                high=hi,
                draws=len(delta) - 1,
            )


def order_check(ds, rows, full, truth, decisions, budget):
    cov = coverage_matrix(rows, intervals_for(truth))
    normal = np.array(
        [int((truth[r["clip"]][r["start"] : r["stop"]] == 0).sum()) for r in rows]
    )
    yes = np.array([r["p"] >= 0.5 for r in full])
    for i, order in enumerate(orders(rows, 200, seed=991)):
        gate = Reserve(RESERVE, len(rows), budget)
        active = np.zeros(len(rows), bool)
        forced = 0
        for j in order:
            d = decisions[j]
            active[j], reason, _ = gate.step(
                d["clip"], rows[j]["original"], d["score"], d["motion"], d["joint"]
            )
            forced += int(reason == "deadline")
        assert active.sum() == budget
        alarm = active & yes
        yield dict(
            dataset=ds,
            shuffle=i,
            covered=cov[:, active].any(1).sum(),
            detected=cov[:, alarm].any(1).sum(),
            far=normal[alarm].sum() / normal.sum(),
            forced=forced,
        )


def verify_replay(ds, rows, results, decision):
    original = json.loads((ROOT / ds / "pruned.json").read_text())["rows"]
    with np.load(ROOT / ds / "frame_scores.npz") as ref:
        np.testing.assert_allclose(
            ref["r6_decoupled_fused"], results["r6"][3]["fused"], rtol=0, atol=1e-7
        )
    stream = json.loads((OUT / f"{ds}_replay.json").read_text())["rows"]
    fused = []
    for row, old, new, gate, w in zip(
        rows, original, stream, decision, results["r7"][2], strict=True
    ):
        assert all(row[k] == old[k] == new[k] for k in KEYS)
        assert new["original"] == row["original"] == old["called"]
        assert new["called"] == gate["called"] == bool(w["called"])
        assert new["reason"] == gate["reason"] and new["credit"] == gate["credit"]
        assert new["p"] == w["p"] and new.get("vlm_id") == w["vlm_id"]
        assert new["alarm"] == bool(w["alarm"])
        np.testing.assert_allclose(new["priority"], gate["score"], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(new["r4_joint"], row["r4_joint"], atol=1e-6)
        fused.extend(np.repeat(new["fused"], np.diff(row["indices"] + [row["stop"]])))
    np.testing.assert_allclose(results["r7"][3]["fused"], fused, atol=1e-6)
