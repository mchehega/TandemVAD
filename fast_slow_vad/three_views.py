import hashlib
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from fast import selected
from fetch_clip import ROOT, SHA
from three_infer import CACHE, DS, clips

WORDS = {
    "ped2": ["bicycle", "skateboard", "skates", "cart", "motor vehicle"],
    "avenue": ["too_close", "bicycle", "throwing", "running", "dancing"],
}
TEMPLATES = [
    "a cropped photo of the {}.",
    "a close-up photo of a {}.",
    "a close-up photo of the {}.",
    "a bright photo of a {}.",
    "a bright photo of the {}.",
    "a dark photo of the {}.",
    "a dark photo of a {}.",
    "a jpeg corrupted photo of the {}.",
    "a jpeg corrupted photo of the {}.",  # 原模板保留两次
    "a blurry photo of the {}.",
    "a blurry photo of a {}.",
    "a photo of a {}.",
    "a photo of the {}.",
    "a photo of a small {}.",
    "a photo of the small {}.",
    "a photo of a large {}.",
    "a photo of the large {}.",
    "a photo of the {} for visual inspection.",
    "a photo of a {} for visual inspection.",
    "a photo of the {} for anomaly detection.",
    "a photo of a {} for anomaly detection.",
]
SCALES = (48, 80, 240)


def crop_batch(frames):
    x = (
        torch.from_numpy(np.stack([cv2.resize(f, (240, 240)) for f in frames]))
        .to("cuda")
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    blocks = []
    for s in SCALES:
        parts = (
            F.unfold(x, kernel_size=s, stride=s).transpose(1, 2).reshape(-1, 3, s, s)
        )
        blocks.append(
            F.interpolate(
                parts, size=224, mode="bilinear", align_corners=False
            ).reshape(4, -1, 3, 224, 224)
        )
    return torch.cat(blocks, dim=1)


def spatial_maps(affinity, keys):
    p = affinity.softmax(dim=-1).permute(2, 0, 1)
    q = p[torch.arange(len(keys), device=p.device), keys]
    maps = []
    start = 0
    for s in SCALES:
        n = 240 // s
        tile = q[:, start : start + n * n].reshape(-1, 1, n, n)
        maps.append(F.interpolate(tile, size=224, mode="bilinear", align_corners=False))
        start += n * n
    mask = torch.stack(maps).mean(0)
    bottom = mask.amin((2, 3), keepdim=True)
    return (mask - bottom) / (mask.amax((2, 3), keepdim=True) - bottom).clamp_min(1e-9)


def temporal_grid(patches, indices):
    crops = patches[:, indices].transpose(0, 1).reshape(-1, 3, 224, 224)
    cells = F.interpolate(crops, size=112, mode="bilinear", align_corners=False)
    return (
        cells.reshape(-1, 2, 2, 3, 112, 112)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(-1, 3, 224, 224)
    )
