import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from transformers import CLIPVisionModel

from loop17_extract import DIGEST, ROOT, dataset, pixels, scaled

OUT = Path(__file__).resolve().parent / "results18"
WORK = Path("/root/loop18")
CAL = [f"training{index:02}" for index in range(13, 17)]
TEST = [f"testing{index:02}" for index in range(1, 13)]


def aggregate(distances):
    return np.sort(distances, axis=-1)[..., -4:].mean(axis=-1)


