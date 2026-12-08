import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "fast_slow_vad"
sys.path[:0] = [str(HERE), str(ENGINE)]
import motion
from frames import sample_indices

FPS = {"ped2": 10, "avenue": 25}


def clips(root):
    streams = {}
    for split, prefix in (("training", "Train"), ("testing", "Test")):
        for folder in (root / split / "frames").iterdir():
            paths = sorted(folder.glob("*.jpg"), key=lambda path: int(path.stem))
            assert [int(path.stem) for path in paths] == list(range(len(paths))), folder
            streams[f"{prefix}{int(folder.name):03d}"] = paths
    return dict(sorted(streams.items()))


def process(item):
    name, paths, fps, target = item
    cv2.setNumThreads(1)
    lags = motion.LAGS[fps]
    np.save(
        target,
        np.stack(
            [
                cv2.imread(str(paths[i]))[:, :, ::-1]
                for i in sample_indices(len(paths), fps)
            ]
        ),
    )
    start = time.perf_counter()
    rows = motion.describe([motion.read_gray(path) for path in paths], lags)
    return name, rows, 1000 * (time.perf_counter() - start) / len(paths)
