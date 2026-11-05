import json
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from ccf_vad.config import load_config
from loop18_features import OUT, TEST, CAL, aggregate, dataset, pixels
from loop18_judge import QUESTION, mark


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
    rng = np.random.default_rng(1801)
    controls = {}
    start = time.monotonic()
    for video in CAL + TEST:
        frames = [
            Image.fromarray(frame).resize((336, 224))
            for frame in pixels(records[video])
        ]
        distances = cache[video + "_dist"]
        references = cache[video + "_ref"]
        calls = np.arange(len(frames))
        if video in TEST:
            calls = np.flatnonzero(aggregate(distances) > meta["threshold"])
            references = rng.integers(len(refs), size=len(frames))
            controls[video + "_ref"] = references
        for history in [True] if video in TEST else [False, True]:
            question = (
                "The first image is a normal reference from this camera. The second is current. "
                if history
                else "This is the current image. "
            )
            question += "Inspect the red box in particular. " + QUESTION
            content = [{"type": "image"} for _ in range(1 + int(history))]
            content.append({"type": "text", "text": question})
            prompt = proc.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            margins = np.full(len(frames), np.nan)
            for offset in range(0, len(calls), 12):
                group = calls[offset : offset + 12]
                images = []
                for index in group:
                    cell = distances[index].argmax()
                    if history:
                        images.append(mark(refs[references[index]], cell))
                    images.append(mark(frames[index], cell))
                batch = proc(
                    text=[prompt] * len(group),
                    images=images,
                    padding=True,
                    return_tensors="pt",
                )
                hidden = model.model(**batch.to("cuda"), use_cache=False)[0][
                    :, -1, :
                ].float()
                scores = torch.nn.functional.linear(hidden, weights)
                margins[group] = (scores[:, 0] - scores[:, 1]).cpu().numpy()
            assert np.isfinite(margins[calls]).all()
            controls[video + str(int(history))] = margins
        print(video, len(calls), round(time.monotonic() - start, 2), flush=True)
    np.savez(OUT / "controls.npz", **controls)


if __name__ == "__main__":
    main()
