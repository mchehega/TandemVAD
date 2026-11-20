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


def score(ds, variant, kind="gt"):
    root = Path("results") / ds / "test_cap"
    ref = read(root / "fixed.json")
    rows = read(OUT / ds / (variant + ".json"))
    y = labels(ds, rows, kind)
    dino = {i for i, r in enumerate(ref) if r["called"]}
    policies = dict(
        all=set(range(len(rows))), uniform=uniform(len(rows), len(dino)), dino=dino
    )
    old_budget = read(Path("results/context") / ds / "test_cap" / "history.json")
    limit = sum(
        int((y[r["clip"]][r["start"] : r["stop"]] == 0).sum())
        for r in old_budget
        if (r["p"] or 0) >= 0.5
    )
    cache = OLD if variant == "plain" else CACHE
    checked = []
    for r, t in zip(rows, ref, strict=True):
        assert all(r[k] == t[k] for k in KEYS)
        assert "scores" not in r and "z" not in r and r.get("box") is None
        e = checked_entry(ds, variant, r, cache)
        if variant == "plain":
            assert e["meta"]["prompt"] == COMMON + CONTEXT[ds] + QUESTION
        else:
            assert "box" not in e["meta"] and "change" not in e["meta"]
        checked.append(e)
    assert len({x["meta"]["model"] for x in checked}) == 1
    if variant == "history":
        assert len({x["meta"]["images"]["history"]["sha256"] for x in checked}) == 1
    stats, ev_all, scans, budgets = [], [], [], []
    for policy, keep in policies.items():
        trace = subset(rows, keep)
        if variant == "plain" and policy in ("uniform", "dino"):
            check_match(trace, ref if policy == "dino" else read(root / "uniform.json"))
        if variant == "history" and policy == "dino":
            check_match(trace, old_budget)
        m, ev, _, _, _ = evaluate(trace, y, cache_dir=cache)
        assert m["calls"] == len(keep)
        m["normal_frames"] = m["frames"] - m["positive"]
        m["input_tokens"] = sum(checked[i]["input_tokens"] for i in keep)
        m["normal_only_alarms"] = sum(
            (r["p"] or 0) >= 0.5 and not y[r["clip"]][r["start"] : r["stop"]].any()
            for r in trace
        )
        m["missed_due_to_filter"] = stats[0]["detected"] - m["detected"] if stats else 0
        head = dict(dataset=ds, input=variant, selection=policy)
        stats.append(dict(**head, **m))
        ev_all.extend(dict(**head, **item) for item in ev)
        if policy != "all":
            assert all(
                a["alarmed"] <= b["alarmed"]
                for a, b in zip(ev, ev_all[: len(ev)], strict=True)
            )
        curve = sweep(ds, "test_cap", variant + "_" + policy, trace, y, limit)
        main = next(item for item in curve if item["threshold"] == 0.5)
        assert (
            main["detected"] == m["detected"]
            and main["false_alarm_frames"] == m["false_alarm_frames"]
        )
        scans.extend(curve)
        admissible = [s for s in curve if s["within_old_fp"]]
        if admissible:
            best = max(
                admissible,
                key=lambda s: (s["detected"], -s["false_alarm_frames"], s["threshold"]),
            )
            budgets.append(dict(fp_cap=limit, **best))
        print(
            ds,
            variant,
            policy,
            "calls",
            m["calls"],
            "events",
            m["detected"],
            "/",
            m["events"],
            "FAR",
            f"{m['far']:.3%}",
            "FP",
            m["false_alarm_frames"],
            flush=True,
        )
    windows = []
    for i, row in enumerate(rows):
        gt = y[row["clip"]]
        windows.append(
            dict(
                dataset=ds,
                input=variant,
                clip=row["clip"],
                start=row["start"],
                stop=row["stop"],
                visual=" ".join(map(str, row["visual"])),
                gt_frames=int(gt[row["start"] : row["stop"]].sum()),
                gt_shown=int(gt[row["visual"]].sum()),
                p=row["p"],
                alarm=int(row["p"] >= 0.5),
                dino=int(i in dino),
                uniform=int(i in policies["uniform"]),
                vlm_id=row["vlm_id"],
            )
        )
    offsets = uniform_offsets(ds, variant, rows, y, policies["uniform"])
    assert offsets[0]["detected"] == stats[1]["detected"]
    assert offsets[0]["false_alarm_frames"] == stats[1]["false_alarm_frames"]
    return stats, ev_all, windows, scans, budgets, offsets


def report():
    tables = {
        name: []
        for name in (
            "summary",
            "events",
            "windows",
            "thresholds",
            "matched_far_posthoc",
            "uniform_offsets",
        )
    }
    for ds in SCENES:
        for variant in VARIANTS:
            scored = score(ds, variant)
            for table, items in zip(tables.values(), scored, strict=True):
                table.extend(items)
    for name, table in tables.items():
        save_csv(OUT / (name + ".csv"), table)
    (OUT / "summary.json").write_text(
        json.dumps(tables["summary"], indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    report()
