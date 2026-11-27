import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from context_metrics import CACHE, checked_entry, read
from fast import uniform
from metrics import evaluate, per_frame, save_csv
from paired_auc import paired
from pilot import coverage_matrix, events, labels
from routing import BASELINES, BUDGET, ROOT, ROUNDS, fast_decisions, pool, route, scores
from vlm_all_metrics import KEYS, subset


def rank_metrics(x, y):
    if not y.any() or y.all():
        return None, None
    return float(roc_auc_score(y, x)), float(average_precision_score(y, x))


def history(ds, rows, split):
    path = (
        ROOT / ds / "control.json"
        if split == "control"
        else Path("results/vlm_all") / ds / "history.json"
    )
    keep = {r["clip"] for r in rows}
    full = [r for r in read(path) if r["clip"] in keep]
    tokens = []
    for r, expected in zip(full, rows, strict=True):
        if any(r[k] != expected[k] for k in KEYS):
            raise ValueError("inconsistent VLM windows")
        tokens.append(checked_entry(ds, "history", r, CACHE)["input_tokens"])
    return full, np.array(tokens)


def alarms_by_source(meta, rows, y, call, alarm, threshold, fast):
    gt = np.concatenate(list(y.values())).astype(bool)
    ev = events(y)
    cov = coverage_matrix(rows, ev)
    times = np.array([r["stop"] for r in rows])
    timely = (
        np.array([times <= b for _, _, b in ev], dtype=bool).reshape(cov.shape) & cov
    )
    lengths = [r["stop"] - r["start"] for r in rows]
    modes = []
    for mode, active in (
        ("standalone", fast),
        ("verified", alarm),
        ("fallback", alarm | (~call & fast)),
    ):
        frame = np.repeat(active, lengths)
        fp = int((frame & ~gt).sum())
        detected = int(cov[:, active].any(1).sum())
        modes.append(
            dict(
                **meta,
                mode=mode,
                threshold=threshold,
                calls=0 if mode == "standalone" else int(call.sum()),
                alarms=int(active.sum()),
                unverified_windows=int((active & ~call).sum())
                if mode != "standalone"
                else int(active.sum()),
                events=len(ev),
                detected=detected,
                timely=int(timely[:, active].any(1).sum()),
                false_alarm_frames=fp,
                normal_frames=int((~gt).sum()),
                far=fp / int((~gt).sum()),
                frame_recall=float(frame[gt].mean()) if gt.any() else None,
            )
        )
    return modes


def detail(meta, trace, truth, cal, rows, name, tokens):
    result, ev, _, _, _ = evaluate(trace, truth, cache_dir=CACHE)
    call = np.array([r["called"] for r in trace])
    alarm = np.array([(r["p"] or 0) >= 0.5 for r in trace])
    gt = np.concatenate(list(truth.values())).astype(bool)
    lengths = np.array([r["stop"] - r["start"] for r in rows])

    def continuous(signals):  # 连续分数只用于排序
        return per_frame(
            [dict(r, scores=v) for r, v in zip(rows, signals, strict=True)], truth, True
        )

    dense = {}
    if name is not None:
        scores_1d = continuous([r[name] for r in rows])
        normal = np.concatenate([r[name] for r in cal])
        scale = float(np.std(normal))
        boost = np.array(
            [0 if r["p"] is None else (2 * r["p"] - 1) * scale for r in trace]
        )
        fused = scores_1d + np.repeat(boost, lengths)
        dense = dict(front=scores_1d, fused=fused)
        front_auc, front_ap = rank_metrics(scores_1d, gt)
        fused_auc, fused_ap = rank_metrics(fused, gt)
        window_auc, window_ap = rank_metrics(np.repeat(pool(rows, name), lengths), gt)
        priority = pool(rows, name)
    else:
        front_auc = front_ap = fused_auc = fused_ap = window_auc = window_ap = None
        priority = [None] * len(rows)
    stats = dict(
        **meta,
        **result,
        tokens=int(tokens[call].sum()),
        front_auc=front_auc,
        front_ap=front_ap,
        window_auc=window_auc,
        window_ap=window_ap,
        fused_auc=fused_auc,
        fused_ap=fused_ap,
        normal_only_alarms=sum(
            bool(a) and not truth[r["clip"]][r["start"] : r["stop"]].any()
            for r, a in zip(rows, alarm, strict=True)
        ),
    )
    windows = [
        dict(
            **meta,
            clip=r["clip"],
            start=r["start"],
            stop=r["stop"],
            score=s,
            called=int(c),
            p=r["p"],
            alarm=int(a),
            vlm_id=r.get("vlm_id"),
            fp=int(a) * int((truth[r["clip"]][r["start"] : r["stop"]] == 0).sum()),
        )
        for r, c, a, s in zip(trace, call, alarm, priority, strict=True)
    ]
    modes = []
    if name is not None:
        thr, fast = fast_decisions(cal, rows, name)
        modes = alarms_by_source(meta, rows, truth, call, alarm, thr, fast)
        assert (
            modes[1]["detected"] == stats["detected"]
            and modes[1]["far"] == stats["far"]
        )
        for w, f in zip(windows, fast, strict=True):
            w.update(
                fast_alarm=int(f), fallback_alarm=int(w["alarm"] if w["called"] else f)
            )
    else:
        for w in windows:
            w.update(fast_alarm=None, fallback_alarm=None)
    return stats, [dict(**meta, **item) for item in ev], windows, modes, dense


def compare(ds, split, kind="gt"):
    cal, rows = scores(ds, split)
    total, n = BUDGET[ds]
    budget = round(len(rows) * total / n)
    masks = {k: route(cal, rows, k, budget) for k in BASELINES + ROUNDS}
    masks["previous"] = np.array([r["original"] for r in rows])
    masks["r6_decoupled"] = masks["previous"]
    indices = uniform(len(rows), budget)
    masks["uniform"] = np.array([i in indices for i in range(len(rows))])
    full, tokens = history(ds, rows, split)
    y = labels(ds, rows, kind)
    metrics, details, windows, modes = [], [], [], []
    arrays = {}
    for method, mask in masks.items():
        meta = dict(dataset=ds, split=split, labels=kind, method=method)
        name = {
            "previous": "r1_route",
            "r6_decoupled": "r4_joint",
            "uniform": None,
        }.get(method, method)
        trace = subset(full, set(np.flatnonzero(mask)))
        stat, ev, win, alarms, dense = detail(meta, trace, y, cal, rows, name, tokens)
        if dense:
            arrays[method] = dense
        if method not in ("previous", "r6_decoupled") or split == "test":
            assert stat["calls"] == budget
        metrics.append(stat)
        details.extend(ev)
        windows.extend(win)
        modes.extend(alarms)
        print(
            ds,
            split,
            kind,
            method,
            stat["calls"],
            "calls",
            stat["covered"],
            "covered",
            stat["detected"],
            "/",
            stat["events"],
            "timely",
            stat["detected_in_time"],
            "FP",
            stat["false_alarm_frames"],
            f"FAR {stat['far']:.2%}",
            "AUC/front,fused",
            round(stat["front_auc"] or 0, 4),
            round(stat["fused_auc"] or 0, 4),
            flush=True,
        )
    ci = []
    if split == "test" and kind == "gt":
        ci = paired(ds, y, arrays, {s["method"]: s for s in metrics})
        np.savez_compressed(
            ROOT / ds / "frame_scores.npz",
            **{f"{k}_{m}": v for k, a in arrays.items() for m, v in a.items()},
            gt=np.concatenate(list(y.values())),
            clips=list(y),
            lengths=list(map(len, y.values())),
        )
    return metrics, details, windows, modes, ci


def report(dev=False):
    results = [[], [], [], [], []]
    for ds in BUDGET:
        for split in ["dev"] if dev else ["dev", "check", "test", "control"]:
            for kind in (
                ["gt", "mask"] if ds == "avenue" and split == "test" else ["gt"]
            ):
                for table, new in zip(results, compare(ds, split, kind), strict=True):
                    table.extend(new)
    for rows, name in zip(
        results, ("summary", "events", "windows", "modes", "paired_auc"), strict=True
    ):
        save_csv(ROOT / (("dev_" if dev else "") + name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    report(**vars(parser.parse_args()))
