import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from context_metrics import CACHE, checked_entry, read
from metrics import save_csv
from paired_auc import auc_draws
from pilot import coverage_matrix, events, labels
from three_heads import robust_heads, window_labels
from three_infer import DS, OUT

PAPER = Path("results/paper")
METHODS = ("anomalydino", "anyanomaly", "headhunt", "r6")
KEYS = ("clip", "a", "b", "start", "stop", "visual", "indices", "fps")


def combine(scores):
    x = np.asarray(scores)
    if (
        x.ndim != 3
        or x.shape[-1] != 3
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
        or not np.allclose(10 * x, np.rint(10 * x))
    ):
        raise ValueError("expected three decimal scores per keyword")
    return (
        np.rint(x.max(axis=1) * 10).astype(int) @ [6, 3, 1]
    ) / 100  # 用整数运算保留并列分数


def head_smooth(values):
    if len(values) < 2:
        return np.array(values)
    radius = min(10, len(values)) // 2
    w = np.exp(-0.5 * (np.arange(-radius, radius + 1) / 1.5) ** 2)
    return np.convolve(values, w / w.sum(), mode="full")[radius : radius + len(values)]


def any_scores(dest, rows, model):
    predictions = []
    counts = []
    for clip, group in groupby(rows, key=lambda r: r["clip"]):
        z = read(dest / "any" / (clip + ".json"))
        spec = z["config"]
        assert (
            z["signature"]
            == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        )
        assert spec["model"] == model and spec["views"] == [
            "key",
            "attention",
            "temporal",
        ]
        assert z["visual"] == [r["visual"] for r in group]
        shape = (len(z["visual"]), len(spec["words"]), 3)
        assert np.shape(z["input_tokens"]) == np.shape(z["scores"]) == shape
        assert shape[1] == 5 and np.min(z["input_tokens"]) > 0
        for k, high in (("keys", 4), ("patches", 35)):
            assert (
                np.shape(z[k]) == shape[:2]
                and np.min(z[k]) >= 0
                and np.max(z[k]) < high
            )
        predictions.append(combine(z["scores"]))
        counts.append(np.sum(z["input_tokens"], axis=(1, 2)))
    return np.concatenate(predictions), np.concatenate(counts)


def audit_probe(dest, ds, fold=None):
    info = read(dest / "heads.json")
    rows = info["rows"]
    source = info["source"]
    train = info["source_rows"]
    assert info["target"] == ds
    if fold is None:
        assert source != ds
    else:
        assert source == ds and info["held_out"] == fold
        assert all(int(r["clip"][4:]) % 2 == fold for r in rows)
        assert all(int(r["clip"][4:]) % 2 != fold for r in train)
    with np.load(dest / "heads.npz") as f:
        np.testing.assert_array_equal(f["y"], window_labels(source, train))
        assert len(rows) == len(f["tokens"]) == len(f["p"])
        assert f["raw"].shape == (2, 1152, 4)
        rss, top = robust_heads(f["raw"])
        np.testing.assert_allclose(f["rss"], rss)
        np.testing.assert_array_equal(f["top"], top)
        assert top.tolist() == [r["layer"] * 32 + r["head"] for r in info["selected"]]
        clf = LogisticRegression(
            C=1.0, solver="liblinear", max_iter=2000, random_state=42
        )
        clf.fit(f["train"], f["y"].astype(int))
        np.testing.assert_allclose(
            clf.predict_proba(f["test"])[:, 1], f["p"], atol=1e-6
        )
        return (
            rows,
            f["p"],
            f["tokens"],
            info["model"],
            dict(
                source=source,
                normal=int((~f["y"]).sum()),
                anomaly=int(f["y"].sum()),
                source_queries=f["source_tokens"].size,
                source_input_tokens=int(f["source_tokens"].sum()),
            ),
        )


def reference_scores(ds, rows, truth):
    base = PAPER / ds
    trace = read(base / "pruned.json")["rows"]

    def compute(clip):
        with np.load(base / (clip + ".npz")) as z:
            d = z["global_d"]
            assert d.shape[1] == 384
            joint = d * z["local_d"] * z["motion"]
            a = np.partition(d, -3, axis=1)[:, -3:].mean(1)
            j = np.partition(joint, -30, axis=1)[:, -30:].mean(1)
            np.testing.assert_allclose(a, np.sort(d, axis=1)[:, -3:].mean(1), atol=1e-7)
            return a, j, z["index"], int(z["length"])

    cal = [compute(f"Train{i:03d}") for i in range(3, 11)]
    threshold = np.quantile(
        np.concatenate([a for a, _, _, _ in cal]), 0.99, method="higher"
    )
    scale = np.std(np.concatenate([j for _, j, _, _ in cal]))
    refs = {clip: compute(clip) for clip in truth}
    dino, joint, alarms, verified, tokens = [], [], [], [], []
    for row, r in zip(rows, trace, strict=True):
        assert all(r[k] == row[k] for k in KEYS)
        a, b = r["a"], r["b"]
        score, j, idx, n = refs[r["clip"]]
        assert n == len(truth[r["clip"]]) and idx[a:b].tolist() == r["indices"]
        assert r["called"] == (r["p"] is not None)
        assert r["alarm"] == ((r["p"] or 0) >= 0.5)
        width = np.diff(r["indices"] + [r["stop"]])
        dino.extend(np.repeat(score[a:b], width))
        alarms.append(bool((score[a:b] > threshold).mean() > 0.5))
        vote = 0.0
        token = 0
        if r["called"]:
            token = checked_entry(ds, "history", r, CACHE)["input_tokens"]
            vote = (2 * r["p"] - 1) * float(scale)
        fused = np.repeat(j[a:b], width).astype(float) + vote
        np.testing.assert_allclose(r["fused"], j[a:b].astype(float) + vote, atol=1e-7)
        joint.extend(fused)
        verified.append(r["alarm"])
        tokens.append(token)
    with np.load(base / "frame_scores.npz") as z:
        np.testing.assert_array_equal(z["gt"], np.concatenate(list(truth.values())))
        np.testing.assert_array_equal(z["clips"], list(truth))
        np.testing.assert_allclose(z["anomalydino_front"], dino, rtol=0, atol=1e-7)
        np.testing.assert_allclose(z["r6_decoupled_fused"], joint, rtol=0, atol=1e-7)
        return (
            z["anomalydino_front"],
            np.array(alarms),
            z["r6_decoupled_fused"],
            np.array(verified),
            np.array(tokens),
            threshold,
        )


def stats(gt, values):
    return dict(auc=roc_auc_score(gt, values), ap=average_precision_score(gt, values))


def by_clip(x, lengths, fn):
    return np.concatenate([fn(v) for v in np.split(x, np.cumsum(lengths)[:-1])])


def window_means(x, lengths):
    return np.array([v.mean() for v in np.split(x, np.cumsum(lengths)[:-1])])


def bootstrap(ds, truth, values):
    n = len(truth)
    draws = np.random.default_rng(20261222).multinomial(n, np.full(n, 1 / n), size=2000)
    counts = np.vstack([np.ones(n, int), draws])
    dist = {m: auc_draws(x, truth, counts) for m, x in values.items()}
    gt = np.concatenate(list(truth.values()))
    for m, d in dist.items():
        np.testing.assert_allclose(d[0], roc_auc_score(gt, values[m]), atol=1e-12)
    for baseline in METHODS[:-1]:
        delta = dist["r6"] - dist[baseline]
        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
        yield dict(
            dataset=ds,
            baseline=baseline,
            delta_auc=delta[0],
            lo=lo,
            hi=hi,
            valid=len(delta) - 1,
        )


def evaluate(ds):
    dest = OUT / ds
    rows, h, ht, model, setup = audit_probe(dest, ds)
    truth = labels(ds, rows)
    gt = np.concatenate(list(truth.values())).astype(bool)
    lengths = [r["stop"] - r["start"] for r in rows]
    window_counts = []
    for clip, group in groupby(rows, key=lambda r: r["clip"]):
        block = list(group)
        assert [r["start"] for r in block] + [len(truth[clip])] == [0] + [
            r["stop"] for r in block
        ]
        window_counts.append(len(block))
    assert (len(rows), len(gt)) == {"ped2": (99, 2010), "avenue": (303, 15324)}[ds]
    a, at = any_scores(dest, rows, model)
    d, da, r, ra, rt, threshold = reference_scores(ds, rows, truth)
    values = dict(
        anomalydino=d,
        anyanomaly=np.repeat(a, lengths),
        headhunt=np.repeat(h, lengths),
        r6=r,
    )
    alarm = dict(anomalydino=da, anyanomaly=a >= 0.5, headhunt=h > 0.65, r6=ra)
    tokens = dict(anomalydino=np.zeros_like(rt), anyanomaly=at, headhunt=ht, r6=rt)
    ev = events(truth)
    overlap = coverage_matrix(rows, ev)
    timely = overlap & np.array(
        [[r["stop"] <= stop for r in rows] for _, _, stop in ev]
    )
    summary = []
    window_records = [
        dict(
            dataset=ds,
            clip=r["clip"],
            start=r["start"],
            stop=r["stop"],
            abnormal_frames=int(truth[r["clip"]][r["start"] : r["stop"]].sum()),
        )
        for r in rows
    ]
    event_records = [dict(dataset=ds, clip=c, start=x, stop=y) for c, x, y in ev]
    for m in METHODS:
        x = values[m]
        means = (
            window_means(x, lengths)
            if m in ("anomalydino", "r6")
            else (a if m == "anyanomaly" else h)
        )
        same = stats(gt, np.repeat(means, lengths))
        fired = alarm[m]
        frame = np.repeat(fired, lengths)
        calls = (tokens[m] > 0).astype(int) * (15 if m == "anyanomaly" else 1)
        hits = overlap[:, fired].any(1)
        active = timely[:, fired].any(1)
        rec = dict(
            dataset=ds,
            method=m,
            frames=len(gt),
            positive=int(gt.sum()),
            windows=len(rows),
            **stats(gt, x),
            window_mean_auc=same["auc"],
            window_mean_ap=same["ap"],
            vlm_windows=int((calls > 0).sum()),
            queries=int(calls.sum()),
            input_tokens=int(tokens[m].sum()),
            generated_tokens=int(3 * calls.sum()) if m == "anyanomaly" else 0,
            alarms=int(fired.sum()),
            detected=int(hits.sum()),
            events=len(ev),
            timely=int(active.sum()),
            fp=int(frame[~gt].sum()),
            normal=int((~gt).sum()),
            far=frame[~gt].mean(),
            frame_recall=frame[gt].mean(),
        )
        summary.append(rec)
        print(
            ds,
            m,
            round(rec["auc"], 6),
            round(rec["ap"], 6),
            rec["detected"],
            rec["far"],
            rec["queries"],
            flush=True,
        )
        for i, row in enumerate(window_records):
            row[m + "_mean"] = means[i]
            row[m + "_alarm"] = int(fired[i])
            row[m + "_queries"] = calls[i]
        for i, row in enumerate(event_records):
            row[m + "_hit"] = int(hits[i])
            row[m + "_timely"] = int(active[i])
    for i, row in enumerate(event_records):
        row["r6_sent_for_review"] = int(overlap[i, rt > 0].any())
        row["only_any_vs_r6"] = int(row["anyanomaly_hit"] and not row["r6_hit"])
    smoothed_a = by_clip(
        values["anyanomaly"],
        list(map(len, truth.values())),
        lambda v: gaussian_filter1d(v, sigma=15),
    )
    smoothed_h = np.repeat(by_clip(h, window_counts, head_smooth), lengths)
    aux = []
    for name, x in (("anyanomaly_smooth", smoothed_a), ("headhunt_smooth", smoothed_h)):
        aux.append(
            dict(
                dataset=ds,
                variant=name,
                clips=len(truth),
                frames=len(gt),
                **stats(gt, x),
            )
        )
    calibration = [dict(dataset=ds, variant="cross", **setup)]
    within = {}
    for fold in (0, 1):
        subset, p, _, key, fit = audit_probe(dest / f"held_out_{fold}", ds, fold)
        assert model == key
        calibration.append(dict(dataset=ds, variant=f"held_out_{fold}", **fit))
        y = labels(ds, subset)
        pred = np.repeat(p, [r["stop"] - r["start"] for r in subset])
        aux.append(
            dict(
                dataset=ds,
                variant=f"headhunt_held_out_{fold}",
                clips=len(y),
                frames=len(pred),
                **stats(np.concatenate(list(y.values())), pred),
            )
        )
        mask = np.repeat([c in y for c in truth], list(map(len, truth.values())))
        np.testing.assert_array_equal(gt[mask], np.concatenate(list(y.values())))
        aux.append(
            dict(
                dataset=ds,
                variant=f"r6_held_out_{fold}",
                clips=len(y),
                frames=len(pred),
                **stats(gt[mask], values["r6"][mask]),
            )
        )
        for w, score in zip(subset, p, strict=True):
            k = (w["clip"], w["start"])
            assert k not in within
            within[k] = (w, score)
    assert len(within) == len(rows)
    assert all(within[r["clip"], r["start"]][0] == r for r in rows)
    pooled = np.repeat([within[r["clip"], r["start"]][1] for r in rows], lengths)
    aux.append(
        dict(
            dataset=ds,
            variant="headhunt_within_pooled",
            clips=len(truth),
            frames=len(gt),
            **stats(gt, pooled),
        )
    )
    np.savez_compressed(
        dest / "scores.npz",
        gt=gt,
        clips=list(truth),
        lengths=list(map(len, truth.values())),
        **values,
        anomalydino_threshold=threshold,
        anyanomaly_smooth=smoothed_a,
        headhunt_smooth=smoothed_h,
        headhunt_within=pooled,
    )
    return (
        summary,
        window_records,
        event_records,
        list(bootstrap(ds, truth, values)),
        aux,
        calibration,
    )


if __name__ == "__main__":
    results = [evaluate(dataset) for dataset in DS]
    for name, blocks in zip(
        ("summary", "windows", "events", "paired_auc", "diagnostics", "calibration"),
        zip(*results),
        strict=True,
    ):
        save_csv(OUT / (name + ".csv"), [r for block in blocks for r in block])
