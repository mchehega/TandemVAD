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


def compare(ds, stream, kind="gt"):
    root = Path("results") / ds / stream
    new = OUT / ds / stream
    original = read(root / "fast.json")
    old = read(root / "fixed.json")
    modes = {"fast": original["rows"], "fixed": old}
    if stream == "test_cap":
        modes.update(
            {k: read(new / (k + ".json")) for k in ["plain", "history", "region"]}
        )
    modes.update(
        both=read(new / "both.json"),
        old_online=read(root / "online.json"),
        online=read(new / "online.json"),
    )
    ref_metrics = {
        r["method"]: r
        for r in read((root if kind == "gt" else root / "pixel_mask") / "metrics.json")
    }
    y = labels(ds, old, kind)
    summary, details, windows, sweeps = [], [], [], []
    details_by_name = {}
    checks = dict(
        dataset=ds, stream=stream, kind=kind, windows=len(old), verified_queries=0
    )
    models = set()
    for name, rows in modes.items():
        cache = OLD if name in ("fast", "fixed", "old_online") else CACHE
        online = name in ("old_online", "online")
        tokens = []
        current_size = 16
        for r, base in zip(rows, old, strict=True):
            fields = ["clip", "start", "stop", "indices", "visual"]
            if not online:
                fields += ["called", "scores", "z", "size"]
            assert all(r[k] == base[k] for k in fields)
            assert r["size"] == current_size
            assert r["written"] == bool(
                online and r["called"] and r["p"] < original["policy"]["normal_gate"]
            )
            if r["written"]:
                current_size = min(current_size + 4, original["policy"]["capacity"])
            if name == "fast" or not r["called"]:
                continue
            e = checked_entry(ds, name, r, cache)
            models.add(e["meta"]["model"])
            checks["verified_queries"] += 1
            tokens.append(e["input_tokens"])
            if name == "plain":
                previous = read(OLD / (base["vlm_id"] + ".json"))
                assert e["meta"]["content"][-1]["text"] == previous["meta"]["prompt"]
                assert e["input_tokens"] == previous["input_tokens"]
        result, per_event, _, _, _ = evaluate(
            rows, y, fast=name == "fast", cache_dir=cache
        )
        negatives = [
            r["stop"] - r["start"]
            for r in rows
            if (r["called"] if name == "fast" else alarm(r))
            and not y[r["clip"]][r["start"] : r["stop"]].any()
        ]
        result["normal_only_alerts"] = len(negatives)
        result["fp_in_normal_windows"] = sum(negatives)
        result["fp_in_mixed_windows"] = result["false_alarm_frames"] - sum(negatives)
        assert result["detected"] <= result["covered"]
        if cache == OLD:
            prior = ref_metrics["online" if name == "old_online" else name]
            for k in (
                "events",
                "calls",
                "alarms",
                "covered",
                "detected",
                "false_alarm_frames",
                "far",
                "event_recall",
            ):
                assert prior[k] == result[k], (ds, name, k)
        if name != "fast":
            curve = sweep(
                ds, stream, name, rows, y, ref_metrics["fixed"]["false_alarm_frames"]
            )
            sweeps.extend(curve)
            main = next(s for s in curve if s["threshold"] == 0.5)
            assert (
                main["detected"] == result["detected"]
                and main["false_alarm_frames"] == result["false_alarm_frames"]
            )
        details_by_name[name] = per_event
        summary.append(
            dict(
                dataset=ds,
                stream=stream,
                method=name,
                **result,
                normal_frames=result["frames"] - result["positive"],
                input_tokens=sum(tokens),
                mean_tokens=float(np.mean(tokens)) if tokens else None,
            )
        )
    assert len(models) == 1
    for i, ev in enumerate(details_by_name["fixed"]):
        info = {k: ev[k] for k in ("clip", "start", "stop", "triggered", "shown")}
        hit = {name: items[i]["alarmed"] for name, items in details_by_name.items()}
        details.append(
            dict(
                dataset=ds,
                stream=stream,
                **info,
                **hit,
                change=hit["both"] - hit["fixed"],
                online_change=hit["online"] - hit["old_online"],
            )
        )
    for j, r in enumerate(old):
        part = y[r["clip"]][r["start"] : r["stop"]]
        now = modes["both"][j]
        wins = {k: v[j]["p"] for k, v in modes.items() if k != "fast"}
        windows.append(
            dict(
                dataset=ds,
                stream=stream,
                clip=r["clip"],
                start=r["start"],
                stop=r["stop"],
                visual=" ".join(map(str, r["visual"])),
                gt_frames=int(part.sum()),
                gt_shown=int(y[r["clip"]][r["visual"]].sum()),
                called=r["called"],
                roi_xyxy=" ".join(map(str, now.get("box") or [])),
                **wins,
                change=int(alarm(now)) - int(alarm(r)),
                new_write=modes["online"][j]["written"],
                old_write=modes["old_online"][j]["written"],
                vlm_id=now.get("vlm_id"),
            )
        )
    if "plain" in modes:
        checks["repeat_alarm_mismatches"] = sum(
            alarm(w) != alarm(v) for w, v in zip(modes["plain"], old)
        )
        checks["repeat_max_abs_change"] = max(
            abs((w["p"] or 0) - (v["p"] or 0)) for w, v in zip(modes["plain"], old)
        )
    checks["frozen_matched_calls"] = sum(r["called"] for r in old)
    checks["recovered"] = sum(d["change"] == 1 for d in details)
    checks["lost"] = sum(d["change"] == -1 for d in details)
    return summary, details, windows, sweeps, checks


def report():
    all_metrics, all_checks = [], []
    test_summary, test_details, test_windows, test_sweeps = [], [], [], []
    for ds in SCENES:
        for stream in STREAMS:
            for kind in (
                ("gt", "mask") if ds == "avenue" and stream == "test_cap" else ("gt",)
            ):
                summary, details, windows, sweeps, checks = compare(ds, stream, kind)
                path = OUT / ds / stream
                if kind == "mask":
                    path = path / "pixel_mask"
                path.mkdir(exist_ok=True, parents=True)
                for stem, data in [
                    ("metrics", summary),
                    ("windows", windows),
                    ("events", details),
                    ("alarm_sweep", sweeps),
                ]:
                    save_csv(path / (stem + ".csv"), data)
                all_checks.append(checks)
                if kind == "mask":
                    continue
                all_metrics.extend(summary)
                if stream == "test_cap":
                    test_summary.extend(summary)
                    test_details.extend(details)
                    test_windows.extend(r for r in windows if r["called"])
                    test_sweeps.extend(sweeps)
                    for s in summary:
                        print(
                            ds,
                            s["method"],
                            "calls",
                            s["calls"],
                            "hits",
                            s["detected"],
                            "/",
                            s["events"],
                            "FAR",
                            f"{s['far']:.3%}",
                            "FP",
                            s["false_alarm_frames"],
                        )
    save_csv(OUT / "summary.csv", test_summary)
    save_csv(OUT / "all_streams.csv", all_metrics)
    save_csv(OUT / "paired_events.csv", test_details)
    save_csv(OUT / "paired_windows.csv", test_windows)
    save_csv(OUT / "alarm_sweep.csv", test_sweeps)
    limits = []
    for ds in SCENES:
        boundary = {
            r["method"]: r["false_alarm_frames"]
            for r in test_summary
            if r["dataset"] == ds
        }
        for reference in ("fixed", "both"):
            limit = boundary[reference]
            for name in ("fixed", "history", "region", "both"):
                feasible = [
                    r
                    for r in test_sweeps
                    if r["dataset"] == ds
                    and r["method"] == name
                    and r["false_alarm_frames"] <= limit
                ]
                best = max(
                    feasible,
                    key=lambda r: (
                        r["detected"],
                        -r["false_alarm_frames"],
                        r["threshold"],
                    ),
                )
                limits.append(dict(reference=reference, fp_limit=limit, **best))
    save_csv(OUT / "matched_far_posthoc.csv", limits)
    (OUT / "checks.json").write_text(
        json.dumps(all_checks, indent=2, allow_nan=False) + "\n"
    )
    (OUT / "all_streams.json").write_text(
        json.dumps(all_metrics, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    report()
