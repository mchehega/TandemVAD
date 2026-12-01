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


def window(model, proc, frames, words, ensemble):
    pix = proc(
        images=[Image.fromarray(img) for img in frames], return_tensors="pt"
    ).pixel_values
    whole = F.normalize(
        model.get_image_features(pixel_values=pix.to("cuda", dtype=model.dtype)).float()
    )
    keys = (whole @ words.T).argmax(dim=0)  # 各词独立选取关键帧
    crops = crop_batch(frames)
    enc = model.get_image_features(pixel_values=crops.flatten(0, 1).to(model.dtype))
    patches = F.normalize(enc.float()).view(4, 35, -1)
    mask = spatial_maps(patches @ ensemble.T, keys)
    best = (patches @ words.T).flatten(0, 1).argmax(dim=0) % 35
    grid = temporal_grid(crops, best)
    rgb = (
        torch.from_numpy(np.stack([cv2.resize(f, (224, 224)) for f in frames]))
        .to("cuda")
        .permute(0, 3, 1, 2)
    )
    views = (
        torch.stack([mask * rgb[keys], 255 * grid], dim=1)
        .permute(0, 1, 3, 4, 2)
        .clamp(0, 255)
        .byte()
    )
    return keys.cpu().numpy(), best.cpu().numpy(), views.cpu().numpy()


@torch.inference_mode()
def generate():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if hashlib.sha256((ROOT / "pytorch_model.bin").read_bytes()).hexdigest() != SHA:
        raise ValueError("CLIP weights do not match")
    model = (
        CLIPModel.from_pretrained(ROOT, local_files_only=True, weights_only=True)
        .eval()
        .half()
        .cuda()
    )
    proc = CLIPProcessor.from_pretrained(ROOT, local_files_only=True, use_fast=False)
    for ds in DS:
        labels = WORDS[ds]

        def encode(names):
            batch = proc(text=names, padding=True, return_tensors="pt").to("cuda")
            return model.get_text_features(**batch).float()

        words = F.normalize(encode(labels))
        ensemble = F.normalize(
            encode([t.format(w) for w in labels for t in TEMPLATES])
            .view(len(words), len(TEMPLATES), -1)
            .mean(1)
        )
        root = CACHE / ds
        root.mkdir(exist_ok=True, parents=True)
        for key, rows, rgb, source in clips(ds):
            out = root / (key + "_views.npz")
            meta = dict(
                source=source,
                weights=SHA,
                templates=TEMPLATES,
                words=labels,
                scales=SCALES,
                visual=[r["visual"] for r in rows],
            )
            signature = hashlib.sha256(
                json.dumps(meta, sort_keys=True).encode()
            ).hexdigest()
            if out.exists():
                with np.load(out) as f:
                    if str(f["signature"]) == signature:
                        continue
            keys, patches, views = map(
                np.stack,
                zip(
                    *(
                        window(
                            model, proc, rgb[selected(r["a"], r["b"])], words, ensemble
                        )
                        for r in rows
                    )
                ),
            )
            tmp = out.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                keys=keys,
                patches=patches,
                views=views,
                signature=signature,
                meta=json.dumps(meta),
            )
            tmp.replace(out)
            print(ds, key, views.shape, flush=True)


if __name__ == "__main__":
    generate()
