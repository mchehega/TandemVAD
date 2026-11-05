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


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    path = load_config()["paths"]["qwen_model"]
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    tokens = [
        proc.tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")
    ]
    assert all(len(token) == 1 for token in tokens)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .cuda()
    )
    weights = model.lm_head.weight[[token[0] for token in tokens]].float()
    records = dict(dataset())
    meta = json.loads((OUT / "bank.json").read_text())
    cache = np.load(OUT / "local.npz")
    refs = [
        Image.fromarray(pixels([records[name][idx]])[0]).resize((336, 224))
        for name, idx in meta["sources"]
    ]
    prompts = {}
    for history in (False, True):
        for box in (False, True):
            question = (
                "The first image is a normal reference from this camera. The second is current. "
                if history
                else "This is the current image. "
            )
            if box:
                question += "Inspect the red box in particular. "
            content = [{"type": "image"} for _ in range(1 + int(history))]
            content.append({"type": "text", "text": question + QUESTION})
            prompts[history, box] = proc.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
    directory = OUT / "answers"
    directory.mkdir(exist_ok=True)
    start = time.monotonic()
    total = 0
    for video in TEST:
        output = directory / (video + ".npz")
        if output.exists():
            continue
        frames = [
            Image.fromarray(frame).resize((336, 224))
            for frame in pixels(records[video])
        ]
        distances = cache[video + "_dist"]
        references = cache[video + "_ref"]
        triggers = aggregate(distances) > meta["threshold"]
        logits = np.full((len(frames), 2, 2, 2), np.nan, dtype=np.float32)
        for box in (False, True):
            calls = np.flatnonzero(triggers) if box else np.arange(len(frames))
            for history in (False, True):
                for first in range(0, len(calls), 12):
                    group = calls[first : first + 12]
                    images = []
                    for index in group:
                        cell = distances[index].argmax()
                        if history:
                            ref = refs[references[index]]
                            images.append(mark(ref, cell) if box else ref)
                        images.append(
                            mark(frames[index], cell) if box else frames[index]
                        )
                    batch = proc(
                        text=[prompts[history, box]] * len(group),
                        images=images,
                        padding=True,
                        return_tensors="pt",
                    )
                    assert len(batch["image_grid_thw"]) == len(images)
                    hidden = model.model(**batch.to("cuda"), use_cache=False)[0][
                        :, -1, :
                    ].float()
                    scores = torch.nn.functional.linear(hidden, weights)
                    assert torch.isfinite(scores).all()
                    logits[group, int(box), int(history)] = scores.cpu().numpy()
                    total += len(group)
        np.savez(output, logits=logits, triggers=triggers)
        print(video, total, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
