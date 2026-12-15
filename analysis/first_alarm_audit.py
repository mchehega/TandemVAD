from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import math
import sys

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
reports = json.loads((source / "metrics.json").read_text(encoding="utf-8"))


def replay(rows, chosen, motion, fps):
    last = 0
    semantic = [False] * len(motion)
    for index in chosen:
        row = rows[index]
        last = max(last, row["stop"]) + math.ceil(row["review_ms"] * fps / 1000)
        for frame in range(last, min(last + fps, len(motion))):
            semantic[frame] = row["p"] >= 0.5
    return semantic, [fast or slow for fast, slow in zip(motion, semantic)]


for ds, report in reports.items():
    fps = report["fps"]
    rows = json.loads((source / ds / "votes.json").read_text(encoding="utf-8"))
    motion = json.loads((source / ds / "motion.json").read_text(encoding="utf-8"))[
        "videos"
    ]
    counts = Counter({(0, 0, 0, 0, 0): 1})
    overlaps = Counter()
    outcomes = Counter()
    clips = Counter()
    for clip, item in sorted(motion.items()):
        fast = item["independent"]
        queries = [row for row in rows if row["clip"] == clip and row["called"]]
        events = [event for event in report["details"] if event["clip"] == clip]
        full = range(len(queries))
        keep = [index for index in full if not fast[queries[index]["stop"] - 1]]
        assert keep == [index for index in full if not queries[index]["skip"]]
        slow, both = replay(queries, full, fast, fps)
        _, reduced = replay(queries, keep, fast, fps)
        truth = [False] * len(fast)
        for event in events:
            begin, end = event["begin"], event["stop"]
            truth[begin:end] = [True] * (end - begin)
            positive = any(
                row["start"] < end and row["stop"] > begin and row["p"] >= 0.5
                for row in queries
            )
            overlaps[positive, any(slow[begin:end])] += 1
            for mode, state in zip(
                ("motion", "semantic", "combined", "skip"), (fast, slow, both, reduced)
            ):
                detected = state[begin:end]
                delay = detected.index(True) / fps if any(detected) else None
                assert delay == event[mode]
            if event["combined"] != event["motion"]:
                print(
                    ds,
                    clip,
                    begin,
                    "motion / joint",
                    event["motion"],
                    event["combined"],
                )
        for name, sequence in (("combined", both), ("skip", reduced)):
            outcomes[name, "tp"] += sum(
                bit and label for bit, label in zip(sequence, truth)
            )
            outcomes[name, "fp"] += sum(
                bit and not label for bit, label in zip(sequence, truth)
            )
        clips[clip] = len(queries) - len(keep)
        if ds != "ped2":
            continue
        begin, end = events[0]["begin"], events[0]["stop"]
        assert len(events) == 1
        options = Counter()
        for size in range(len(queries) + 1):
            for selected in combinations(full, size):
                _, state = replay(queries, selected, fast, fps)
                hits = state[begin:end]
                delay = hits.index(True) / fps
                options[
                    size,
                    int(delay <= 2),
                    sum(hits),
                    sum(state) - sum(hits),
                    int(delay == events[0]["combined"]),
                ] += 1
        total = Counter()
        for previous, weight in counts.items():
            for outcome, mult in options.items():
                if previous[0] + outcome[0] <= 8:
                    total[
                        tuple(left + right for left, right in zip(previous, outcome))
                    ] += weight * mult
        counts = total
    print(ds, "positive overlap vs. live", overlaps, "saved per clip", clips, outcomes)
    for (name, metric), count in outcomes.items():
        assert report["metrics"][name][metric] == count
    if ds == "ped2":
        selected = {key: count for key, count in counts.items() if key[0] == 8}
        denominator = sum(selected.values())
        assert denominator == math.comb(22, 8)
        print(
            "subsets",
            denominator,
            "by2s, tp, fp, unchanged",
            [
                sum(key[index] * count for key, count in selected.items()) / denominator
                for index in range(1, 5)
            ],
        )
        print(
            "all unchanged",
            sum(cnt for key, cnt in selected.items() if key[4] == 12) / denominator,
        )
        print(
            "equal or better recall and FP",
            sum(cnt for key, cnt in selected.items() if key[2] >= 1039 and not key[3])
            / denominator,
        )
