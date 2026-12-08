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


def run(ds, split, kind="gt"):
    cal, rows = scores(ds, split)
    prev = np.array([r["original"] for r in rows])
    budget = int(prev.sum())
    if split == "test":
        assert (budget, len(rows)) == BUDGET[ds]
    decision = route(MOTION, cal, rows, budget)
    nxt = np.array([e["called"] for e in decision])
    reserve = reserve_route(RESERVE, cal, rows, budget)
    cons = np.array([e["called"] for e in reserve])
    full, tokens = history(ds, rows, split)  # 选窗后才读取模型回答
    truth = labels(ds, rows, kind)
    results = {}
    for m, mask in [("r6", prev), ("motion", nxt), ("r7", cons)]:
        trace = subset(full, set(np.flatnonzero(mask)))
        stats, ev, windows, _, dense = detail(
            dict(dataset=ds, split=split, labels=kind, method=m),
            trace,
            truth,
            cal,
            rows,
            "r4_joint",
            tokens,
        )
        assert stats["calls"] == budget and stats["writes"] == 0
        stats["replaced"] = int((prev & ~mask).sum())
        stats["deadline_calls"] = {
            "r6": 0,
            "motion": sum(x["forced"] for x in decision),
            "r7": sum(x["reason"] == "deadline" for x in reserve),
        }[m]
        stats["delta_events"] = (
            stats["detected"] - results["r6"][0]["detected"] if m != "r6" else 0
        )
        print(
            ds,
            split,
            kind,
            m,
            *(
                stats[k]
                for k in [
                    "calls",
                    "covered",
                    "shown",
                    "detected",
                    "events",
                    "detected_in_time",
                    "false_alarm_frames",
                ]
            ),
            *(
                round(stats[k], 5) if stats[k] is not None else "-"
                for k in ["far", "fused_auc", "fused_ap", "frame_recall"]
            ),
            flush=True,
        )
        results[m] = (stats, ev, windows, dense)
    assert len({s["tokens"] for s, _, _, _ in results.values()}) == 1
    summary = [v[0] for v in results.values()]
    if split != "test" or kind != "gt":
        return summary, [], [], [], []
    verify_replay(ds, rows, results, reserve)
    with Path("results/three/events.csv").open() as f:
        prior = [r for r in csv.DictReader(f) if r["dataset"] == ds]
    events = []
    for base, *variants in zip(prior, *(v[1] for v in results.values()), strict=True):
        item = dict(
            dataset=ds,
            clip=base["clip"],
            start=int(base["start"]),
            stop=int(base["stop"]),
            anyanomaly=int(base["anyanomaly_hit"]),
            only_any_vs_r6=int(base["only_any_vs_r6"]),
        )
        for m, e in zip(results, variants, strict=True):
            assert all(e[k] == item[k] for k in ("clip", "start", "stop"))
            item.update(
                {
                    m + "_" + k: e[k]
                    for k in (
                        "triggered",
                        "shown",
                        "alarmed",
                        "alarm_while_active",
                        "delay_frames",
                    )
                }
            )
        assert item["r6_alarmed"] == int(base["r6_hit"])
        item["delta"] = item["r7_alarmed"] - item["r6_alarmed"]
        events.append(item)
    windows = []
    for i, (r, d) in enumerate(zip(rows, reserve, strict=True)):
        item = dict(
            dataset=ds,
            **d,
            abnormal_frames=int(truth[r["clip"]][r["start"] : r["stop"]].sum()),
        )
        item.pop("called")
        for method, (_, _, win, _) in results.items():
            for k in ("called", "p", "alarm", "fp", "vlm_id"):
                item[method + "_" + k] = win[i][k]
        windows.append(item)
    np.savez_compressed(
        OUT / f"{ds}_frames.npz",
        gt=np.concatenate(list(truth.values())),
        clips=list(truth),
        lengths=list(map(len, truth.values())),
        **{m: v[3]["fused"] for m, v in results.items()},
    )
    return (
        summary,
        windows,
        events,
        list(intervals(ds, truth, results)),
        list(order_check(ds, rows, full, truth, reserve, budget)),
    )


if __name__ == "__main__":
    tables = []
    for ds in BUDGET:
        for split in ("dev", "check", "test", "control"):
            tables.append(run(ds, split))
        if ds == "avenue":
            tables.append(run(ds, "test", "mask"))
    for name, records in zip(
        ("summary", "windows", "events", "paired", "orders"), zip(*tables), strict=True
    ):
        save_csv(OUT / (name + ".csv"), [r for table in records for r in table])
