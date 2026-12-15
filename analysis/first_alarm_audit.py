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
