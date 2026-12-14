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
