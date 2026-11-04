import json
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from ccf_vad.config import load_config
from loop18_features import OUT, TEST, aggregate, dataset, pixels

QUESTION = (
    "This surveillance camera monitors a pedestrian walkway. People walking are normal. "
    "Is there a bicycle, skateboard, motor vehicle or other non-pedestrian traffic "
    "in the current image? Answer only Yes or No."
)


def mark(image, cell):
    marked = image.copy()
    row, col = divmod(int(cell), 7)
    left, top = max(0, min(4, col - 1)), max(0, min(4, row - 1))
    box = (
        left * image.width // 7,
        top * image.height // 7,
        (left + 3) * image.width // 7 - 1,
        (top + 3) * image.height // 7 - 1,
    )
    ImageDraw.Draw(marked).rectangle(box, outline="red", width=2)
    return marked


