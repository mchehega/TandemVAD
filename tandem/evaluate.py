import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVENTS = ROOT / "fast_slow_vad/results/r7/events.csv"
SIZES = {
    "ped2": (2010, 1648, 12),
    "avenue": (15324, 3867, 47),
}  # 总帧数、异常帧数、事件数


def vlm_alarm(rows, length, fps, skip):
    state, last = np.zeros(length, bool), 0
    for row in rows:
        if row["called"] and not (skip and row["skip"]):
            last = max(last, row["stop"]) + math.ceil(row["review_ms"] * fps / 1000)
            state[last : last + fps] = row["p"] >= 0.5
    return state


def load(directory):
    motion = json.loads((directory / "motion.json").read_text())
    votes = json.loads((directory / "votes.json").read_text())
    return motion, votes


def simulate(directory):
    motion, votes = load(directory)
    fps, groups = motion["fps"], {}
    for clip, record in motion["videos"].items():
        rows = [row for row in votes if row["clip"] == clip]
        fast = np.array(record["independent"], bool)
        assert rows[0]["start"] == 0 and rows[-1]["stop"] == len(fast)
        assert all(
            row["skip"] == bool(row["called"] and fast[row["stop"] - 1]) for row in rows
        )
        slow = vlm_alarm(rows, len(fast), fps, skip=False)
        groups[clip] = dict(
            motion=fast,
            semantic=slow,
            combined=fast | slow,
            skip=fast | vlm_alarm(rows, len(fast), fps, skip=True),
        )
    return groups, votes, fps


def spans(dataset):
    with EVENTS.open(encoding="utf-8") as stream:
        return [
            (r["clip"], int(r["start"]), int(r["stop"]))
            for r in csv.DictReader(stream)
            if r["dataset"] == dataset
        ]


def evaluate(dataset, groups, votes, fps):
    events = spans(dataset)
    truth = {
        clip: np.zeros(len(group["motion"]), bool) for clip, group in groups.items()
    }
    for clip, begin, end in events:
        truth[clip][begin:end] = True
    frames = sum(map(len, truth.values()))
    positives = int(sum(mask.sum() for mask in truth.values()))
    assert (frames, positives, len(events)) == SIZES[dataset]
    details = [dict(clip=clip, begin=begin, stop=end) for clip, begin, end in events]
    metrics = {}
    for mode in ("motion", "semantic", "combined", "skip"):
        answers = [
            r
            for r in votes
            if mode != "motion" and r["called"] and not (mode == "skip" and r["skip"])
        ]
        delays = []
        for event in details:
            mask = groups[event["clip"]][mode][event["begin"] : event["stop"]]
            event[mode] = int(np.argmax(mask)) / fps if mask.any() else None
            if mask.any():
                delays.append(event[mode])
        tp = int(sum((groups[clip][mode] & truth[clip]).sum() for clip in groups))
        fp = int(sum((groups[clip][mode] & ~truth[clip]).sum() for clip in groups))
        times = [row["review_ms"] for row in answers]
        metrics[mode] = dict(
            calls=len(answers),
            tokens=sum(row["tokens"] for row in answers),
            hits=len(delays),
            by2s=sum(delay <= 2 for delay in delays),
            median_hit_s=float(np.median(delays)),
            tp=tp,
            fp=fp,
            recall=tp / positives,
            far=fp / (frames - positives),
            review_p95_ms=float(np.percentile(times, 95)) if times else None,
        )
    return dict(
        fps=fps,
        frames=frames,
        positives=positives,
        events=len(events),
        metrics=metrics,
        details=details,
    )


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    report = {ds: evaluate(ds, *simulate(source / ds)) for ds in SIZES}
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(report, indent=2, allow_nan=False))
    for ds, item in report.items():
        for mode, row in item["metrics"].items():
            print(
                f"{ds:7s}{mode:9s} calls {row['calls']:3d}  recall {100 * row['recall']:6.2f}  "
                f"FAR {100 * row['far']:5.2f}  delay {row['median_hit_s']:.2f}s"
            )


if __name__ == "__main__":
    main()
