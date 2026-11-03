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


@torch.inference_mode()
def main():
    assert hashlib.sha256((ROOT / "ped2.tar.gz").read_bytes()).hexdigest() == DIGEST
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    dino = (
        AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True)
        .eval()
        .cuda()
    )
    name = "openai/clip-vit-base-patch16"
    clip = CLIPModel.from_pretrained(name, local_files_only=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    words = [
        "a surveillance photo of pedestrians walking on a sidewalk",
        "a surveillance photo of a cyclist riding a bicycle on a sidewalk",
        "a surveillance photo of a vehicle driving along a sidewalk",
        "a surveillance photo of a person skateboarding on a sidewalk",
    ]
    tokens = tokenizer(words, padding=True, return_tensors="pt").to("cuda")
    concepts = F.normalize(clip.get_text_features(**tokens), dim=-1)
    meta = dict(
        gpu=torch.cuda.get_device_name(), archive=DIGEST, prompts=words, videos={}
    )
    for video, paths in dataset():
        rgb = pixels(paths)
        feats, patches = [], []
        for start in range(0, len(paths), 32):
            batch = (
                torch.from_numpy(rgb[start : start + 32])
                .cuda()
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            inputs = scaled(
                batch, (224, 336), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            )
            local = (
                dino(inputs)
                .last_hidden_state[:, 1:]
                .transpose(1, 2)
                .reshape(len(batch), 384, 16, 24)
            )
            pooled = F.avg_pool2d(local, 2).flatten(2).transpose(1, 2)
            patches.append(F.normalize(pooled, dim=-1).half().cpu().numpy())
            inputs = scaled(
                batch,
                (224, 224),
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            )
            feats.append(
                F.normalize(clip.get_image_features(pixel_values=inputs), dim=-1)
            )
        global_features = torch.cat(feats)
        logits = global_features @ concepts.T
        text = logits[:, 1:].max(dim=1).values - logits[:, 0]
        np.savez(
            ROOT / f"{video}.npz",
            clip=global_features.cpu().numpy(),
            patch=np.concatenate(patches),
            text=text.cpu().numpy(),
        )
        meta["videos"][video] = dict(
            shape=list(rgb.shape), first=paths[0].name, last=paths[-1].name
        )
        print(video, rgb.shape, flush=True)
    (OUT / "features.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
