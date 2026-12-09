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


def main():
    parser = argparse.ArgumentParser(
        description=(
            "第 1 步（CPU）：读取逐帧图像，写出视觉前端所需的采样帧，并完成运动分支的建库、校准与逐帧报警。\n"
            "\n"
            "目录约定：FRAMES/training/frames/01/*.jpg 与 FRAMES/testing/frames/01/*.jpg，文件名为从 0 开始的帧号。\n"
        )
    )
    parser.add_argument("dataset", choices=FPS)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--out", type=Path, default=HERE.parent / "outputs")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    fps, lags = FPS[args.dataset], motion.LAGS[FPS[args.dataset]]
    streams = clips(args.frames)
    source = ENGINE / "data" / args.dataset
    dest = args.out / args.dataset
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, rows, ms in pool.map(
            process, [(k, p, fps, source / f"{k}.npy") for k, p in streams.items()]
        ):
            records[name] = rows
            print(name, len(rows), f"{ms:.1f} ms/frame", flush=True)
    manifest = dict(
        fps=fps,
        clips={name: dict(frames=len(paths)) for name, paths in streams.items()},
    )
    (source / "manifest.json").write_text(json.dumps(manifest))
    normal = {name: rows for name, rows in records.items() if name.startswith("Train")}
    threshold = motion.calibrate(normal, lags)
    raw = motion.samples(list(normal.values()), lags)
    np.save(dest / "bank.npy", raw)
    bank = motion.MotionBank(raw)
    videos = {}
    for name, rows in records.items():
        if name.startswith("Test"):
            scores = bank.scores(rows).max(1)
            videos[name] = dict(
                scores=scores.tolist(),
                independent=motion.alarms(scores, threshold).tolist(),
            )
    (dest / "motion.json").write_text(
        json.dumps(dict(fps=fps, threshold=threshold, videos=videos))
    )
    print(args.dataset, "threshold", threshold, "bank", len(raw))


if __name__ == "__main__":
    main()
