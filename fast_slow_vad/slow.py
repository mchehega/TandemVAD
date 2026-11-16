import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from fast import selected

COMMON = (
    "These are four consecutive surveillance frames in time order, top left to bottom right. "
    "Inspect the entire scene, including small distant objects. "
)
CONTEXT = {
    "ped2": (
        "This path is for pedestrians only. People walking are normal. A bicycle, skateboard, "
        "skates, cart, or motor vehicle traveling on the path is abnormal. "
    ),
    "avenue": (
        "This is a pedestrian walkway. Walking, waiting and standing are normal. Running, "
        "jumping, throwing or dropping objects, unusual gestures, fighting, falling, "
        "riding a vehicle or moving against the pedestrian flow are abnormal. "
    ),
}
QUESTION = (
    "Is there a visible abnormal event in any panel? Answer with exactly Yes or No."
)


class Judge:
    def __init__(
        self,
        device="cuda",
        model="models/qwen3-vl-8b",
        cache_only=False,
        split=False,
        compact=False,
    ):
        self.root = Path("cache/vlm")
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = "cuda:0" if device == "cuda" else device
        self.model = Path(model)
        self.precision = "bf16" if device.startswith("cuda") else "fp32"
        self.model_key = hashlib.sha256(
            (self.model / "config.json").read_bytes()
            + (self.model / "model.safetensors.index.json").read_bytes()
            + self.model.resolve().name.encode()
        ).hexdigest()
        self.resident = 36
        self.compact = compact
        self.split = split
        self.ready = False
        self.cache_only = cache_only
        self.fresh = self.hits = 0
        self.keys = {}
        self.last = None
