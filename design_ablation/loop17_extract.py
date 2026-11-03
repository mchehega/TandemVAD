import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, CLIPModel, AutoTokenizer

ROOT = Path("/root/loop17")
OUT = Path(__file__).resolve().parent / "results17"
DIGEST = "5fee2130539942ebf0a948bc3907ffdcb2a51f559dbfeeb6163a990391946042"


def dataset():
    for split, count in (("training", 16), ("testing", 12)):
        for index in range(1, count + 1):
            video = f"{split}{index:02d}"
            folder = ROOT / "ped2" / split / "frames" / f"{index:02d}"
            paths = sorted(folder.glob("*.jpg"), key=lambda path: int(path.stem))
            ids = [int(path.stem) for path in paths]
            assert len(ids) in (120, 150, 180) and np.all(np.diff(ids) == 1)
            yield video, paths


def pixels(paths):
    return np.stack(
        [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) for path in paths]
    )


def scaled(images, size, mean, std):
    batch = F.interpolate(images, size=size, mode="bicubic", antialias=True).clamp(0, 1)
    return (batch - batch.new_tensor(mean)[None, :, None, None]) / batch.new_tensor(
        std
    )[None, :, None, None]


