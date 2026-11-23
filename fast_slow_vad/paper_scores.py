import json
from pathlib import Path

import cv2
import numpy as np

from fast import load_clip

ROOT = Path("results/paper")
SEED = ("Train001", "Train002")
CAL = tuple(f"Train{i:03}" for i in range(3, 11))
CONTROL = tuple(f"Train{i:03}" for i in range(11, 17))


def dino_distances(x, refs, batch=4):
    all_d, local_d = [], []
    bank = refs.reshape(-1, refs.shape[-1])
    for i in range(0, len(x), batch):
        q = x[i : i + batch]
        sim = (q.reshape(-1, q.shape[-1]) @ bank.T).reshape(
            len(q), q.shape[1], *refs.shape[:2]
        )
        all_d.append(1 - sim.max(axis=(2, 3)))
        local_d.append(1 - sim.diagonal(axis1=1, axis2=3).max(axis=1))
        del sim
    return tuple(np.maximum(0, np.concatenate(v)) for v in (all_d, local_d))


def rgb(ds, clip, count=None):
    with np.load(Path("cache") / ds / (clip + ".npz")) as z:
        return np.stack(
            [
                cv2.resize(f, (340, 220), interpolation=cv2.INTER_AREA)
                for f in z["rgb"][:count]
            ]
        ).astype(np.float32)


def masks(images, background, mass):
    bg = background.copy()
    for image in images:
        fg = np.abs(image - bg).mean(-1) >= 25
        yield cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 2)
        mass += 1
        bg += (image - bg) / mass


def squared_regions(frame, bank):
    summed = np.stack(  # 用积分图计算区域误差
        [
            cv2.integral(cv2.absdiff(frame, other) ** 2, sdepth=cv2.CV_64F)[::20, ::20]
            for other in bank
        ]
    )
    return (
        summed[:, 2:, 2:]
        - summed[:, :-2, 2:]
        - summed[:, 2:, :-2]
        + summed[:, :-2, :-2]
    )


def tubes(distances, ends):
    return sum(distances[-1 - i][ends - i] for i in range(4))
