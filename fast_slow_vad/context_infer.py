import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from fast import Policy, run, selected
from infer import save
from slow import COMMON, CONTEXT, QUESTION, Judge

OUT = Path("results/context")
CACHE = Path("cache/context_vlm")
SCENES = ("ped2", "avenue")
STREAMS = ("test_cap", "normal_cap", "long_cap")
MODES = ("both", "history", "region", "plain")
REFERENCE = "Train001"
REF_POS = selected(0, 16)


def proposal(maps, top, width, height):
    if maps.shape != (4, 384) or not np.isfinite(maps).all() or not 1 <= top <= 384:
        raise ValueError("need four 16x24 DINO grids and a valid top-k")
    hot = np.zeros_like(maps)
    ix = np.argpartition(maps, -top, axis=1)[:, -top:]
    np.put_along_axis(hot, ix, np.take_along_axis(maps, ix, axis=1), axis=1)
    heat = hot.sum(axis=0).reshape(16, 24)
    kernel = np.ones((6, 8))  # 中心图块权重略高
    kernel[1:-1, 1:-1] += 0.02
    kernel[2:-2, 2:-2] += 0.01
    windows = np.lib.stride_tricks.sliding_window_view(heat, kernel.shape)
    mass = (windows * kernel).sum(axis=(-1, -2))
    y, x = np.unravel_index(mass.argmax(), mass.shape)
    y, x = int(np.clip(y - 1, 0, 8)), int(np.clip(x - 1, 0, 14))
    rect = [
        x * width // 24,
        y * height // 16,
        (x + 10) * width // 24,
        (y + 8) * height // 16,
    ]
    block = maps.reshape(4, 16, 24)[:, y : y + 8, x : x + 10].reshape(4, -1)
    n = min(top, block.shape[1])
    score = np.partition(block, -n, axis=-1)[:, -n:].mean(axis=1)
    return rect, [round(float(s), 3) for s in score]


def sheet(frames, box=None, width=None):
    if len(frames) != 4:
        raise ValueError("four panels required")
    images = [Image.fromarray(f) for f in frames]
    w, h = images[0].size
    out = Image.new("RGB", (2 * w, 2 * h))
    for i, im in enumerate(images):
        if box:
            x0, y0, x1, y1 = box
            ImageDraw.Draw(im).rectangle(
                (x0, y0, x1 - 1, y1 - 1), outline=(255, 192, 0), width=2
            )
        out.paste(im, ((i % 2) * w, (i // 2) * h))
    if width is not None:
        out = out.resize((width, round(width * h / w)), Image.Resampling.LANCZOS)
    return out


def read_images(ds, clip):
    with np.load(Path("cache") / ds / (clip + ".npz")) as f:
        return f["rgb"], f["index"]


def sha(im):
    return hashlib.sha256(im.tobytes()).hexdigest()
