import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from pilot import coverage_matrix, events, labels

METHODS = ["fast", "fixed", "uniform", "online", "uniform_online"]


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rate(n, d):
    return float(n / d) if d else None


def per_frame(rows, y, fast):
    values = []
    cursor = {k: 0 for k in y}
    for r in rows:
        k, a, b = r["clip"], r["start"], r["stop"]
        if cursor[k] != a or b <= a or b > len(y[k]):
            raise ValueError(f"frame gap or overlap {k}/{a}:{b}")
        cursor[k] = b
        if fast:
            scores = np.repeat(r["scores"], np.diff(r["indices"] + [b]))
        else:
            if r["called"] != (r["p"] is not None):
                raise ValueError("missing/unrequested VLM output")
            scores = np.full(b - a, r["p"] or 0.0, dtype=float)
        if len(scores) != b - a or not np.isfinite(scores).all():
            raise ValueError("invalid scores")
        values.append(scores)
    assert cursor == {k: len(v) for k, v in y.items()}
    return np.concatenate(values)


def evaluate(rows, y, fast=False, *, cache_dir=Path("cache/vlm")):
    gt = np.concatenate(list(y.values())).astype(bool)
    length = np.array([r["stop"] - r["start"] for r in rows])
    seen = np.array([int(y[r["clip"]][r["visual"]].sum()) for r in rows])
    event_list = events(y)
    cov = coverage_matrix(rows, event_list)
    visible = coverage_matrix(rows, event_list, True)
    fired = np.array([r["called"] for r in rows])
    queried = np.zeros_like(fired) if fast else fired
    alarm = fired if fast else np.array([(r["p"] or 0.0) >= 0.5 for r in rows])
    write = np.array([r["written"] for r in rows])
    if np.any(write & ~queried):
        raise ValueError("unqueried write")
    frame_alarm = np.repeat(alarm, length)
    frame_query = np.repeat(queried, length)
    frame_score = per_frame(rows, y, fast)
    assert len(frame_score) == len(gt)
    true_alarm = int(np.sum(frame_alarm & gt))
    false_alarm = int(np.sum(frame_alarm & ~gt))
    ev = []
    for i, (k, a, b) in enumerate(event_list):
        alarm_rows = np.flatnonzero(cov[i] & alarm)
        first_end = None if not len(alarm_rows) else rows[alarm_rows[0]]["stop"]
        ev.append(
            dict(
                clip=k,
                start=a,
                stop=b,
                triggered=int(np.any(cov[i] & fired)),
                shown=int(np.any(visible[i] & queried)),
                alarmed=int(bool(len(alarm_rows))),
                alarm_while_active=int(first_end is not None and first_end <= b),
                delay_frames=None if first_end is None else first_end - a,
            )
        )
    timings = []
    for i in np.flatnonzero(queried):
        item = json.loads((Path(cache_dir) / (rows[i]["vlm_id"] + ".json")).read_text())
        assert item["p"] == rows[i]["p"] and item["meta"]["visual"] == rows[i]["visual"]
        timings.append(item["ms"])
    den = len(ev)
    result = dict(
        frames=len(gt),
        positive=int(gt.sum()),
        windows=len(rows),
        calls=int(queried.sum()),
        call_rate=float(queried.mean()),
        frames_queried=float(frame_query.mean()),
        candidate_windows=int(fired.sum()),
        events=den,
        covered=sum(v["triggered"] for v in ev),
        coverage=rate(sum(v["triggered"] for v in ev), den),
        shown=sum(v["shown"] for v in ev),
        alarms=int(alarm.sum()),
        detected=sum(v["alarmed"] for v in ev),
        event_recall=rate(sum(v["alarmed"] for v in ev), den),
        detected_in_time=sum(v["alarm_while_active"] for v in ev),
        auc=float(roc_auc_score(gt, frame_score)) if 0 < gt.sum() < len(gt) else None,
        ap=float(average_precision_score(gt, frame_score)) if gt.any() else None,
        far=rate(false_alarm, (~gt).sum()),
        false_alarm_frames=false_alarm,
        frame_recall=rate(true_alarm, gt.sum()),
        writes=int(write.sum()),
        contaminated_writes=int(np.sum(write & (seen > 0))),
        contaminated_frames=int(seen[write].sum()),
        vlm_seconds=float(sum(timings) / 1000),
        vlm_ms_median=float(np.median(timings)) if timings else None,
        index_ms_per_sample=(
            float(sum(r["ms"] for r in rows) / sum(len(r["scores"]) for r in rows))
            if all("scores" in r for r in rows)
            else None
        ),
    )
    thirds = []
    boundaries = np.cumsum(length)
    for j, ids in enumerate(np.array_split(np.arange(len(rows)), 3)):
        start, stop = boundaries[ids[0]] - length[ids[0]], boundaries[ids[-1]]
        normal = ~gt[start:stop]
        thirds.append(
            dict(
                third=j + 1,
                windows=len(ids),
                calls=int(queried[ids].sum()),
                call_rate=float(queried[ids].mean()),
                normal=int(normal.sum()),
                abnormal=int((~normal).sum()),
                events_touching=int(cov[:, ids].any(1).sum()),
                events_covered=int(cov[:, ids[fired[ids]]].any(1).sum()),
                events_alarmed=int(cov[:, ids[alarm[ids]]].any(1).sum()),
                false_alarms=int((frame_alarm[start:stop] & normal).sum()),
                far=rate((frame_alarm[start:stop] & normal).sum(), normal.sum()),
                writes=int(write[ids].sum()),
                contaminated=int((write[ids] & (seen[ids] > 0)).sum()),
            )
        )
    return result, ev, thirds, frame_score, frame_alarm


def report(dataset, directory, kind="gt"):
    root = Path("results") / dataset / directory
    base = json.loads((root / "fast.json").read_text())
    traces = {"fast": base["rows"]}
    methods = METHODS[1:] + (
        ["strict", "uniform_strict"] if directory.endswith("_cap") else []
    )
    for method in methods:
        traces[method] = json.loads((root / (method + ".json")).read_text())
    for name, ref in [
        (m, m.partition("_")[2] or "fixed") for m in methods if m.startswith("uniform")
    ]:
        assert sum(r["called"] for r in traces[name]) == sum(
            r["called"] for r in traces[ref]
        )
    y = labels(dataset, traces["fast"], kind)
    summary, details, segments, frames, windows, sensitivity = [], [], [], {}, [], []
    truth = np.concatenate(list(y.values())).astype(bool)
    intervals = events(y)
    cov = coverage_matrix(traces["fast"], intervals)
    for m, rows in traces.items():
        meta = dict(dataset=dataset, stream=directory, method=m)
        metrics, ev, thirds, score, alarm = evaluate(rows, y, m == "fast")
        if m.startswith("uniform"):
            metrics["index_ms_per_sample"] = None
        if m != "fast":
            p = np.array([r["p"] if r["called"] else -1 for r in rows])
            for threshold in (
                0.01,
                0.05,
                0.15,
                0.25,
                0.5,
                0.75,
                0.9,
            ):  # 固定调用和回写记录
                active = p >= threshold
                hits = int(cov[:, active].any(1).sum())
                fp = int(((score >= threshold) & ~truth).sum())
                sensitivity.append(
                    dict(
                        **meta,
                        threshold=threshold,
                        alarms=int(active.sum()),
                        events=len(intervals),
                        detected=hits,
                        recall=rate(hits, len(intervals)),
                        far=rate(fp, (~truth).sum()),
                    )
                )
                if threshold == 0.5:
                    assert (
                        hits == metrics["detected"]
                        and fp == metrics["false_alarm_frames"]
                    )
        summary.append(dict(**meta, **metrics))
        details.extend(dict(**meta, **item) for item in ev)
        segments.extend(dict(**meta, **item) for item in thirds)
        frames[m] = score
        frames[m + "_alarm"] = alarm.astype(int)
        for r in rows:
            g = y[r["clip"]]
            if r["written"] and not r["p"] < (
                0.01 if m == "strict" else base["policy"]["normal_gate"]
            ):
                raise ValueError("gate violation")
            windows.append(
                dict(
                    **meta,
                    clip=r["clip"],
                    start=r["start"],
                    stop=r["stop"],
                    gt_frames=int(g[r["start"] : r["stop"]].sum()),
                    gt_seen=int(g[r["visual"]].sum()),
                    frames=" ".join(map(str, r["visual"])),
                    score=float(np.mean(r["scores"])),
                    peak_z=max(r["z"]),
                    trigger=r["called"],
                    p=r["p"],
                    write=r["written"],
                    bank=r["size"],
                    vlm_id=r.get("vlm_id"),
                )
            )
    out = root if kind == "gt" else root / "pixel_mask"
    out.mkdir(exist_ok=True)
    save_csv(out / "metrics.csv", summary)
    save_csv(out / "events.csv", details)
    save_csv(out / "thirds.csv", segments)
    save_csv(out / "windows.csv", windows)
    save_csv(out / "alarm_sweep.csv", sensitivity)
    (out / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with gzip.open(out / "frames.csv.gz", "wt") as file:
        w = csv.writer(file)
        w.writerow(["clip", "frame", "gt", *frames])
        cursor = 0
        for clip, truth in y.items():
            for i, value in enumerate(truth):
                w.writerow(
                    [clip, i, value, *[series[cursor] for series in frames.values()]]
                )
                cursor += 1
    return summary, segments


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()
    dataset = args.dataset
    all_results, all_thirds = [], []
    for name in ["test", "test_cap", "long", "long_cap", "normal", "normal_cap"]:
        summary, segments = report(dataset, name)
        all_results.extend(summary)
        all_thirds.extend(segments)
        for r in summary:
            print(
                name,
                r["method"],
                *(
                    f"{k}={round(r[k], 4) if r[k] is not None else '-'}"
                    for k in (
                        "calls",
                        "coverage",
                        "event_recall",
                        "auc",
                        "ap",
                        "far",
                        "writes",
                        "contaminated_writes",
                    )
                ),
            )
        if (
            dataset == "avenue"
            and name.startswith("test")
            and Path("data/avenue/Test001_mask.npy").exists()
        ):
            report(dataset, name, "mask")
    save_csv(Path("results") / dataset / "summary.csv", all_results)
    save_csv(Path("results") / dataset / "time_thirds.csv", all_thirds)
