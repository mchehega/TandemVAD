import hashlib
import json
import zipfile

import cv2
import numpy as np
from scipy.io import loadmat

from loop17_extract import ROOT
from loop18_features import TEST
from loop19_policy import OUT as LIVE
from loop20_motion import OUT, LAGS


def verify():
    for name, digest in json.loads((OUT / "freeze.json").read_text()).items():
        path = (OUT.parent if name.startswith("loop20_") else OUT) / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def localize(data, truth, active, local, decisions):
    coverage = []
    with zipfile.ZipFile("/root/loop19/ped2slice12.zip") as archive:
        for index, row in enumerate(data):
            buf = archive.read(f"frame{index + 1:03d}.bmp")
            mask = cv2.imdecode(np.frombuffer(buf, np.uint8), 0) > 0
            assert bool(mask.any()) == bool(truth[index])
            horizontal, vertical = np.rint(row[4:6]).astype(int)
            inside = mask[
                max(0, vertical - 8) : vertical + 24,
                max(0, horizontal - 8) : horizontal + 8,
            ]
            coverage.append(float(inside.sum() / max(1, mask.sum())))
    coverage = np.array(coverage)
    return dict(
        peak=float(data[truth, 0].max()),
        peak_frame=int(np.argmax(np.where(truth, data[:, 0], -1)) + 1),
        half_covered=int((coverage >= 0.5).sum()),
        overlap=int((coverage > 0).sum()),
        half_covered_active=int(((coverage >= 0.5) & active).sum()),
        half_covered_queried=int(((coverage >= 0.5) & local).sum()),
        half_covered_yes=int(((coverage >= 0.5) & local & decisions).sum()),
        requests=[
            dict(
                frame=int(index + 1),
                coverage=round(float(coverage[index]), 4),
                yes=bool(decisions[index]),
                event=bool(truth[index]),
            )
            for index in np.flatnonzero(local)
        ],
    )


def main():
    verify()
    bundle = np.load(OUT / "predictions.npz")
    motion = np.load(OUT / "motion.npz")
    threshold = json.loads((OUT / "motion.json").read_text())["threshold"]
    answers = json.loads((OUT / "answers.json").read_text())
    events = loadmat(ROOT / "ped2/ped2.mat")["gt"].ravel()
    modes = [
        key[len("testing01_") :]
        for key in bundle
        if key.startswith("testing01_") and key != "testing01_local"
    ]
    details = {mode: [] for mode in modes}
    funnel, latency, diagnostic = [], [], {}
    for name, span in zip(TEST, events, strict=True):
        data = motion[name]
        start, stop = span[:, 0].astype(int)
        frames = np.arange(1, len(data) + 1)
        truth = (frames >= start) & (frames <= stop)
        active = data[:, 0] > threshold
        local = bundle[name + "_local"]
        baseline_alarm, baseline_calls = bundle[name + "_baseline"]
        joint = bundle[name + "_ordered"][1]
        live = [
            json.loads(line)
            for line in (LIVE / "live" / (name + ".jsonl")).read_text().splitlines()
        ]
        assert np.array_equal(baseline_alarm, [row["alarm"] for row in live])
        decisions = np.zeros(len(data), bool)
        for row in answers[name]:
            index = row["index"]
            if local[index]:
                decisions[index] = row["ordered"][0] > 0
                latency.append(row["ordered"][1])
        funnel.append(
            dict(
                video=name,
                event=int(truth.sum()),
                active_event=int((truth & active).sum()),
                active_normal=int((~truth & active).sum()),
                local_event=int((local & truth).sum()),
                local_normal=int((local & ~truth).sum()),
                yes_event=int((local & truth & decisions).sum()),
                yes_normal=int((local & ~truth & decisions).sum()),
                displaced=int((baseline_calls & ~joint).sum()),
            )
        )
        if name == "testing12":
            diagnostic = localize(data, truth, active, local, decisions)
        for mode in modes:
            alarm, requests = bundle[name + "_" + mode]
            assert np.all(np.diff(np.flatnonzero(requests)) >= 10)
            if mode not in ("baseline", "motion_raw", "motion_judged"):
                assert np.array_equal(requests, joint)
            predicted = np.flatnonzero(alarm & truth)
            calls = requests.copy()
            if mode == "motion_raw":
                calls[:] = False
            if mode == "bypass":
                calls &= ~local
            details[mode].append(
                dict(
                    video=name,
                    hit=int(len(predicted) > 0),
                    tp=len(predicted),
                    fp=int((alarm & ~truth).sum()),
                    calls=int(calls.sum()),
                    first=int(predicted[0] + 1) if len(predicted) else None,
                    gained=int((truth & alarm & ~baseline_alarm).sum()),
                    lost=int((truth & ~alarm & baseline_alarm).sum()),
                )
            )
    totals = {
        mode: {
            key: sum(row[key] for row in rows)
            for key in ("hit", "tp", "fp", "calls", "gained", "lost")
        }
        for mode, rows in details.items()
    }
    assert (
        sum(row["event"] for row in funnel) == 1648
        and sum(len(motion[name]) for name in TEST) == 2010
    )
    summary = {
        key: sum(row[key] for row in funnel) for key in funnel[0] if key != "video"
    }
    timings = np.percentile(latency, [50, 95, 100]).tolist() if latency else []
    result = dict(
        totals=totals,
        funnel=summary,
        video12=diagnostic,
        local_ms=timings,
        videos=details,
        stages=funnel,
    )
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2))
    for mode, row in totals.items():
        print(mode, *row.values())
    print(summary, diagnostic, timings)


if __name__ == "__main__":
    main()
