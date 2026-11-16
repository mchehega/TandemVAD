import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from transformers import Dinov2Model

from frames import sample_indices

MODEL = Path("models/dinov2-small")
RECIPE = "dinov2-small_224x336_final_l2_2hz_v1"


def extract(dataset, device="cpu", threads=8, batch=16):
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    src = Path("data") / dataset
    dst = Path("cache") / dataset
    dst.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((src / "manifest.json").read_text())
    model_hash = hashlib.sha256((MODEL / "model.safetensors").read_bytes()).hexdigest()
    encoder = (
        Dinov2Model.from_pretrained(MODEL, local_files_only=True)
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)
    std = torch.tensor([0.229, 0.224, 0.225], device=device)
    metadata = {}
    with torch.inference_mode():
        for clip, item in manifest["clips"].items():
            path = dst / (clip + ".npz")
            frames = np.load(src / (clip + ".npy"), mmap_mode="r")
            fps = manifest.get("fps", 10)
            n = item["frames"]
            idx = sample_indices(n, fps)
            samples = frames[idx] if len(frames) == n else frames
            assert len(samples) == len(idx) and len(samples) >= 4
            if samples.ndim == 3:
                samples = np.repeat(samples[..., None], 3, -1)
            key = hashlib.sha256(
                samples.tobytes() + idx.tobytes() + (model_hash + RECIPE).encode()
            ).hexdigest()
            if path.exists():
                with np.load(path) as z:
                    if str(z["key"]) == key:
                        metadata[clip] = dict(
                            samples=len(idx), seconds=float(z["seconds"]), key=key
                        )
                        continue
            start = perf_counter()
            patch = []
            for i in range(0, len(idx), batch):
                arr = np.stack(
                    [
                        cv2.resize(f, (336, 224), interpolation=cv2.INTER_CUBIC)
                        for f in samples[i : i + batch]
                    ]
                )
                x = torch.as_tensor(arr, device=device).float() / 255
                x = ((x - mean) / std).permute(0, 3, 1, 2).contiguous()
                h = encoder(x).last_hidden_state[:, 1:]
                assert h.shape[1:] == (384, 384)
                patch.append(
                    torch.nn.functional.normalize(h, dim=-1).half().cpu().numpy()
                )
            seconds = perf_counter() - start
            temp = path.with_suffix(".tmp.npz")
            np.savez(
                temp,
                x=np.concatenate(patch),
                rgb=samples,
                index=idx,
                n=n,
                fps=fps,
                key=key,
                seconds=seconds,
            )
            temp.replace(path)
            metadata[clip] = dict(samples=len(idx), seconds=seconds, key=key)
            print(clip, len(idx), round(seconds, 3), flush=True)
    (dst / "features.json").write_text(
        json.dumps(
            dict(
                recipe=RECIPE,
                model=model_hash,
                clips=metadata,
                seconds=sum(i["seconds"] for i in metadata.values()),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["ped2", "avenue"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=8, type=int)
    parser.add_argument("--batch", default=16, type=int)
    extract(**vars(parser.parse_args()))
