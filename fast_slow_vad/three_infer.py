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


def extract_heads(batch):
    model = load_qwen()
    for ds in DS:
        root = CACHE / ds
        root.mkdir(exist_ok=True, parents=True)
        for key, rows, rgb, source in clips(ds):
            out = root / (key + "_heads.npz")
            inputs = [rgb[selected(r["a"], r["b"])] for r in rows]
            meta = dict(
                source=source,
                model=model.model_key,
                prompts=PROMPTS,
                visual=[r["visual"] for r in rows],
            )
            signature = hashlib.sha256(
                json.dumps(meta, sort_keys=True).encode()
            ).hexdigest()
            if out.is_file():
                with np.load(out) as arr:
                    if str(arr["signature"]) == signature:
                        continue
            result = {}
            for name, prompt in PROMPTS.items():
                xs, tokens = zip(
                    *(
                        head_batch(model, inputs[i : i + batch], prompt)
                        for i in range(0, len(inputs), batch)
                    )
                )
                result[name] = np.concatenate(xs)
                result[name + "_tokens"] = np.concatenate(tokens)
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, **result, signature=signature, meta=json.dumps(meta))
            tmp.replace(out)
            print(ds, key, len(rows), result["coarse"].shape, "windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    extract_heads(**vars(parser.parse_args()))
