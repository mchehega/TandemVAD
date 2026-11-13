import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from loop17_extract import DIGEST, ROOT, dataset
from loop18_features import CAL, TEST

SYMMETRIC = os.getenv("LOOP20_DISTANCE", "positive") == "symmetric"
OUT = Path(__file__).resolve().parent / (
    "results20_symmetric" if SYMMETRIC else "results20"
)
LAGS = (0, 4, 8, 12)
GRID = np.mgrid[16:216:6, 8:352:6][::-1].reshape(2, -1).T.copy().astype(np.float32)
PATCH = np.mgrid[-8:24:2, -8:8:2][::-1].reshape(2, -1).T.copy().astype(np.float32)
LK = dict(winSize=(13, 13), maxLevel=2)


def sample(image, centers):
    coords = centers[:, None, :] + PATCH
    return cv2.remap(image, coords, None, cv2.INTER_LINEAR).astype(np.float32)


def tracks(images):
    points = [GRID]
    valid = np.ones(len(GRID), bool)
    for current, past in zip(images, images[1:]):
        prev, status, _ = cv2.calcOpticalFlowPyrLK(
            current, past, points[-1], None, **LK
        )
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(past, current, prev, None, **LK)
        valid &= (status & reverse).ravel().astype(bool)
        valid &= np.linalg.norm(back - points[-1], axis=1) <= 1
        valid &= ((prev >= [8, 8]) & (prev < [352, 216])).all(1)
        points.append(prev)
    trajectory = np.stack(points, 1)
    speed = np.linalg.norm(trajectory[:, 0] - trajectory[:, -1], axis=1) / LAGS[-1]
    valid &= speed > 0
    if not valid.any():
        return np.zeros((1, 3), np.float32), np.zeros((1, len(LAGS), 2), np.float32)
    trajectory, speed = trajectory[valid], speed[valid]
    target = sample(images[0], trajectory[:, 0])
    aligned = np.zeros_like(target)
    fixed = np.zeros_like(target)
    for step, past in enumerate(images[1:], 1):
        aligned += np.abs(target - sample(past, trajectory[:, step]))
        fixed += np.abs(target - sample(past, trajectory[:, 0]))

    def halves(error):
        return error.reshape(len(error), 2, -1).mean(2) / (len(images) - 1)

    moving, stationary = halves(aligned), halves(fixed)
    gain = (stationary - moving) / (stationary + moving + 1)
    coherent = speed * gain.min(1).clip(min=0)
    order = np.argsort(coherent)[-32:]
    return np.column_stack((coherent, gain))[order], trajectory[order]
