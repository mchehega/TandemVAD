import csv
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
BASE = BUILD / "fast_slow_vad"

TABLE1 = {
    ("ped2", "anomalydino"): (91.75, 98.22, 1.66, 0, 0),
    ("ped2", "anyanomaly"): (91.11, 97.26, 6.63, 1485, 249282),
    ("ped2", "headhunt"): (85.09, 95.78, 20.72, 99, 37620),
    ("ped2", "ours"): (92.33, 98.30, 3.31, 22, 14608),
    ("avenue", "anomalydino"): (69.98, 37.08, 30.83, 0, 0),
    ("avenue", "anyanomaly"): (67.85, 46.48, 5.46, 4545, 960207),
    ("avenue", "headhunt"): (70.40, 46.19, 57.11, 303, 275124),
    ("avenue", "ours"): (85.40, 71.17, 3.03, 40, 47560),
}
TABLE2 = {
    "motion": ((0, 2.45, 60.44, 0.00), (0, 5.76, 1.37, 0.01)),
    "live/sem": ((22, 2.50, 10.13, 0.83), (40, 2.32, 6.05, 2.54)),
    "live/full": ((22, 2.00, 64.08, 0.83), (40, 2.40, 7.42, 2.55)),
    "live/gate_end": ((8, 2.00, 63.05, 0.00), (40, 2.40, 7.42, 2.55)),
    "cache/base/gate_end": ((9, 2.10, 62.44, 0.00), (40, 2.28, 6.31, 2.92)),
    "cache/sg/gate_end": ((8, 2.00, 63.05, 0.00), (40, 2.42, 6.80, 2.32)),
    "cache/full/gate_end": ((49, 1.85, 69.96, 4.97), (302, 0.58, 28.89, 9.92)),
}
TABLE3 = {
    "经 VLM 确认后报警": (83.01, 1.38),
    "直接报警": (88.47, 2.49),
    "仅当前画面": (78.70, 3.87),
    "加入正常参考画面": (86.77, 3.87),
    "加入判为正常的窗口": (64.50, 0.00),
    "保持不变": (69.17, 0.83),
}
TABLE4 = {
    "uniform": (40, 9.48, 2.50),
    "weighted": (40, 20.84, 1.93),
    "no_schedule": (40, 18.75, 4.16),
    "ours": (40, 21.46, 3.03),
    "all": (303, 71.79, 18.91),
}
failures = []


def run(script, *args, cwd=ROOT):
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    done = subprocess.run(
        [sys.executable, str(script), *map(str, args)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if done.returncode:
        raise SystemExit(
            f"{script} 运行失败\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}"
        )


def check(table, row, actual, expected):
    ok = len(actual) == len(expected) and all(
        abs(a - b) < 0.00501 for a, b in zip(actual, expected)
    )
    print(
        "  " + ("一致  " if ok else "不一致"),
        row,
        " ".join(f"{value:g}" for value in actual),
    )
    if not ok:
        failures.append((table, row, actual, expected))


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
