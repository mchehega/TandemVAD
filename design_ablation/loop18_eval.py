import csv
import hashlib
import json

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score
from loop18_features import OUT, ROOT, TEST, aggregate


def rising(mask):
    return mask & ~np.r_[False, mask[:-1]]


def count(truth, alarm, query, write):
    start = np.flatnonzero(truth)[0]
    return dict(
        hit=int(alarm[truth].any()),
        tp=int(alarm[truth].sum()),
        fp=int(alarm[~truth].sum()),
        fp_runs=int(rising(alarm & ~truth).sum()),
        calls=int(query.sum()),
        writes=int(write.sum()),
        writes_on_event=int(write[truth].sum()),
        onset30=int(start > 0 and rising(alarm)[start : start + 30].any()),
        start_observable=int(start > 0),
        positive=int(truth.sum()),
        negative=int((~truth).sum()),
    )


def main():
    hashes = json.loads((OUT / "freeze.json").read_text())
    for name, digest in hashes.items():
        assert hashlib.sha256((OUT.parent / name).read_bytes()).hexdigest() == digest
    metadata = json.loads((OUT / "bank.json").read_text())
    outputs = np.load(OUT / "predictions.npz")
    local = np.load(OUT / "local.npz")
    intervals = loadmat(ROOT / "ped2/ped2.mat")["gt"].ravel()
    assert len(intervals) == len(TEST)
    truth = {}
    for video, span in zip(TEST, intervals):
        labels = np.zeros(metadata["lengths"][video], dtype=bool)
        assert span.shape == (2, 1)
        begin, end = span[:, 0].astype(int)
        assert 1 <= begin <= end <= len(labels)
        labels[begin - 1 : end] = True
        truth[video] = labels
    actual = np.concatenate(list(truth.values()))
    assert len(actual) == 2010 and actual.sum() == 1648
    visual = np.concatenate([aggregate(local[video + "_dist"]) for video in TEST])
    print("Small AUROC", roc_auc_score(actual, visual))
    variants = [
        key[len("testing01_") :]
        for key in outputs.files
        if key.startswith("testing01_")
    ]
    details, summary = {}, {}
    normal_desc = np.sort(visual[~actual])[::-1]
    for method in variants:
        records = [count(truth[name], *outputs[name + "_" + method]) for name in TEST]
        details[method] = records
        totals = {key: sum(item[key] for item in records) for key in records[0]}
        totals.update(
            fpr=totals["fp"] / totals["negative"],
            recall=totals["tp"] / totals["positive"],
        )
        if method.startswith("d0"):
            cutoff = (
                normal_desc[totals["fp"]]
                if totals["fp"] < len(normal_desc)
                else -np.inf
            )
            matched = visual > cutoff
            totals["matched_small_fp"] = int(matched[~actual].sum())
            totals["matched_small_tp"] = int(matched[actual].sum())
            start = 0
            hits = 0
            for labels in truth.values():
                hits += int(matched[start : start + len(labels)][labels].any())
                start += len(labels)
            totals["matched_small_hit"] = hits
        summary[method] = totals
        print(
            method,
            *(
                totals[name]
                for name in (
                    "hit",
                    "tp",
                    "fp",
                    "fp_runs",
                    "calls",
                    "writes",
                    "writes_on_event",
                )
            ),
        )
    draws = np.random.default_rng(18).multinomial(12, np.full(12, 1 / 12), 10000)
    paired = {}
    for first, second in [
        ("write_history", "focus_history"),
        ("focus_history", "focus_current"),
        ("focus_history", "random_reference"),
        ("cascade_history", "cascade_current"),
        ("write_history", "small"),
        ("cascade_history", "random_schedule"),
        ("cal_focus_history", "cal_focus_current"),
    ]:
        diff = {}
        for metric, denom in (("tp", "positive"), ("fp", "negative"), ("hit", None)):
            left = details["d0_" + first]
            right = details["d0_" + second]
            numerator = np.array(
                [row[metric] - other[metric] for row, other in zip(left, right)]
            )
            base = np.array([row[denom] if denom else 1 for row in left])
            valid = draws @ base > 0
            values = (draws[valid] @ numerator) / (draws[valid] @ base)
            diff[metric] = [
                float(numerator.sum() / base.sum()),
                *np.percentile(values, [2.5, 97.5]).tolist(),
            ]
        paired[first + " vs " + second] = diff
    result = dict(
        summary=summary,
        paired=paired,
        ordered_videos=TEST,
        details=details,
        small_auc=roc_auc_score(actual, visual),
    )
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with (OUT / "scorecard.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", *summary["d0_small"]])
        writer.writeheader()
        for method, row in summary.items():
            writer.writerow(dict(method=method, **row))


if __name__ == "__main__":
    main()
