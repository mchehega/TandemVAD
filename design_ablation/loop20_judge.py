import hashlib
import json
import time

import cv2
import numpy as np
import torch
from PIL import Image

from loop17_extract import dataset
from loop18_features import TEST
from loop19_live import Detector, read_rgb
from loop19_policy import Policy, OUT as LIVE
from loop20_motion import OUT, LAGS, tracks

TASK = (
    "This is a pedestrian walkway. Inspect the moving subject near the center. "
    "Look for rolling or gliding rather than alternating steps. "
    "Is the subject riding or using wheeled transport? Answer only Yes or No."
)
ORDERS = {
    "ordered": [3, 2, 1, 0],
    "reverse": [0, 1, 2, 3],
    "shuffled": [2, 0, 3, 1],
    "single": [0],
}


def crops(frames, index, trajectory):
    result = []
    for lag, (horizontal, vertical) in zip(LAGS, trajectory):
        left = int(np.clip(round(horizontal) - 32, 0, 296))
        top = int(np.clip(round(vertical) - 24, 0, 176))
        crop = frames[index - lag][top : top + 64, left : left + 64]
        result.append(Image.fromarray(crop).resize((224, 224)))
    return result


@torch.inference_mode()
def ask(detector, images):
    started = time.monotonic()
    prefix = "These views are in time order. " if len(images) > 1 else ""
    content = [{"type": "image"} for _ in images] + [
        {"type": "text", "text": prefix + TASK}
    ]
    prompt = detector.proc.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    batch = detector.proc(text=[prompt], images=images, return_tensors="pt").to("cuda")
    hidden = detector.model.model(**batch, use_cache=False)[0][:, -1, :].float()
    scores = torch.nn.functional.linear(hidden, detector.weights)
    margin = float(scores[0, 0] - scores[0, 1])
    assert np.isfinite(margin)
    return margin, (time.monotonic() - started) * 1000


def schedule(appearance, motion):
    state = Policy(0)
    return np.array(
        [
            state.request(index, bool(trigger))
            for index, trigger in enumerate(appearance | motion)
        ]
    )


def predict(requests, yes, delay=1):
    state = Policy(0)
    alarm = np.zeros_like(requests)
    for index in range(len(alarm)):
        if index >= delay and requests[index - delay]:
            state.receive(index, yes[index - delay])
        alarm[index] = state.alarm(index, 0)
    return np.stack((alarm, requests))
