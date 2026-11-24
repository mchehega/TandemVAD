import json
from pathlib import Path

import numpy as np

from context_infer import ContextJudge
from fast import Policy, load_clip, run
from paper_scores import CAL, CONTROL, ROOT, SEED
from slow import Judge


def joint_score(frame, prev, refs, top=30):
    if not 1 <= top <= len(frame):
        raise ValueError("invalid top count")
    if prev is None:
        return 0.0, 0
    sim = np.einsum("kpd,pd->kp", refs, frame)
    location = np.maximum(0.0, 1 - sim.max(axis=0))
    motion = np.maximum(0.0, 1 - np.einsum("pd,pd->p", prev, frame))
    weight = location * motion
    upper = location * weight  # 同位置距离是全局距离的上界
    bank = refs.reshape(-1, frame.shape[-1])

    def exact(ids):
        distances = np.maximum(0.0, 1 - (frame[ids] @ bank.T).max(axis=1))
        return weight[ids] * distances

    first = np.argpartition(upper, -top)[-top:]
    best = exact(first)
    extra = (upper + 1e-5 * weight >= best.min()) & (weight > 0)  # 给浮点误差留出余量
    extra[first] = False
    if extra.any():
        best = np.concatenate((best, exact(np.flatnonzero(extra))))
    return float(np.partition(best, -top)[-top:].mean()), len(best)
