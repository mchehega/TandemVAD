import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image

from fast import selected
from vlm_all import all_windows

OUT = Path("results/three")
CACHE = Path("cache/three")
DS = ("ped2", "avenue")
PROMPTS = {
    "coarse": "Identify any abnormal events or safety hazards in this video.",
    "detailed": "Analyze the video for anomalies. Describe any violent activities, accidents, or deviations from normal patterns in detail.",
}


def clips(ds):
    for clip, rows in groupby(all_windows(ds), key=lambda r: r["clip"]):
        with np.load(Path("cache") / ds / (clip + ".npz")) as z:
            yield clip, list(rows), z["rgb"], str(z["key"])


def load_qwen():
    import torch

    from slow import Judge

    model = Judge()
    model.load()
    free, total = torch.cuda.mem_get_info()
    limit = min(32000 * 2**20, free + torch.cuda.memory_reserved() - 2500 * 2**20)
    if limit < 19000 * 2**20:
        raise RuntimeError("insufficient GPU headroom")
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total))
    model.proc.tokenizer.padding_side = "left"
    return model


def head_batch(model, frames, prompt):
    import torch

    chat = [
        dict(
            role="user",
            content=[dict(type="image") for _ in range(4)]
            + [dict(type="text", text=prompt)],
        )
    ]
    template = model.proc.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True
    )
    inputs = model.proc(
        text=[template] * len(frames),
        images=[Image.fromarray(img) for f in frames for img in f],
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    assert (
        len(inputs.image_grid_thw) == 4 * len(frames)
        and inputs.attention_mask[:, -1].all()
    )
    layers = model.net.model.language_model.layers
    outputs = []

    def capture(module, args):
        outputs.append(args[0][:, -1, :].detach().clone())

    handles = [
        layer.self_attn.o_proj.register_forward_pre_hook(capture) for layer in layers
    ]
    try:
        with torch.inference_mode():
            model.net(**inputs, use_cache=False, logits_to_keep=1)
            assert len(outputs) == len(layers) == 36
            heads = (
                torch.stack(outputs, 1)
                .view(len(frames), 36, 32, 128)
                .half()
                .cpu()
                .numpy()
            )
    finally:
        for h in handles:
            h.remove()
    if not np.isfinite(heads).all():
        raise ValueError("invalid attention features")
    return heads, inputs.attention_mask.sum(dim=1).cpu().numpy()
