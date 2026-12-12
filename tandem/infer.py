import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "fast_slow_vad"
sys.path.insert(0, str(ENGINE))


def route(dataset, out, device):
    from extract import extract
    from r7_replay import BUDGET, CAL, SEED, Features, Policy, Router, load_clip, run

    motion = json.loads((out / dataset / "motion.json").read_text())["videos"]
    extract(dataset, device=device, threads=3 if device == "cuda" else 8)
    budget, count = BUDGET[dataset]
    keys = json.loads((Path("cache") / dataset / "features.json").read_text())["clips"]
    reference = np.concatenate([load_clip(dataset, key)[0][:24] for key in SEED])
    config = Policy(cap=True, cooldown=4)
    normal = run(
        dataset, SEED + CAL, "normal", config, route_window=Features(reference)
    )
    rows = run(
        dataset,
        keys,
        "test",
        config,
        route_window=Router(reference, normal, count, budget),
    )
    assert len(rows) == count and sum(row["called"] for row in rows) == budget
    for row in rows:
        assert max(row["visual"]) < row["stop"]
        row["skip"] = bool(  # 只看窗口末帧是否已报警
            row["called"] and motion[row["clip"]]["independent"][row["stop"] - 1]
        )
    (out / dataset / "routes.json").write_text(json.dumps(rows, allow_nan=False))
    print(dataset, "selected", budget, "skipped", sum(row["skip"] for row in rows))
