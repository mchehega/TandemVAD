import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from transformers import CLIPVisionModel

from loop17_extract import DIGEST, ROOT, dataset, pixels, scaled

OUT = Path(__file__).resolve().parent / "results18"
WORK = Path("/root/loop18")
CAL = [f"training{index:02}" for index in range(13, 17)]
TEST = [f"testing{index:02}" for index in range(1, 13)]


def aggregate(distances):
    return np.sort(distances, axis=-1)[..., -4:].mean(axis=-1)


@torch.inference_mode()
def main():
    assert hashlib.sha256((ROOT / "ped2.tar.gz").read_bytes()).hexdigest() == DIGEST
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    encoder = (
        CLIPVisionModel.from_pretrained(
            "openai/clip-vit-base-patch16", local_files_only=True
        )
        .eval()
        .cuda()
    )
    samples = list(dataset())
    features = {}
    for name, paths in samples:
        rgb = pixels(paths)
        chunks = []
        for start in range(0, len(paths), 48):
            batch = (
                torch.from_numpy(rgb[start : start + 48])
                .cuda()
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            inputs = scaled(
                batch,
                (224, 224),
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            )
            tokens = encoder(inputs).last_hidden_state[:, 1:]
            assert tokens.shape[1:] == (196, 768)
            dense = tokens.transpose(1, 2).reshape(len(batch), 768, 14, 14)
            features49 = functional.avg_pool2d(dense, 2).flatten(2).transpose(1, 2)
            chunks.append(functional.normalize(features49, dim=-1))
        features[name] = torch.cat(chunks)
        assert features[name].shape == (len(paths), 49, 768)
    sources = [
        (name, index)
        for name, paths in samples[:12]
        for index in range(0, len(paths), 4)
    ]
    bank = torch.stack([features[name][index] for name, index in sources])
    results = {}
    for name in CAL + TEST:
        current = features[name]
        similarities = torch.bmm(
            current.transpose(0, 1), bank.permute(1, 2, 0)
        ).transpose(0, 1)
        distances = (1 - similarities.amax(-1)).cpu().numpy()
        references = similarities.mean(dim=1).argmax(dim=1).cpu().numpy()
        self_sim = torch.bmm(
            current.transpose(0, 1), current.permute(1, 2, 0)
        ).transpose(0, 1)
        np.save(WORK / (name + ".npy"), (1 - self_sim).cpu().numpy())
        results[name + "_dist"] = distances
        results[name + "_ref"] = references
    threshold = float(
        np.quantile(
            np.concatenate([aggregate(results[name + "_dist"]) for name in CAL]), 0.99
        )
    )
    np.savez_compressed(OUT / "local.npz", **results)
    doc = dict(
        archive=DIGEST,
        gpu=torch.cuda.get_device_name(),
        model=encoder.config._name_or_path,
        threshold=threshold,
        sources=sources,
        lengths={name: len(paths) for name, paths in samples},
    )
    (OUT / "bank.json").write_text(json.dumps(doc, indent=1))
    print(doc["gpu"], len(sources), threshold, flush=True)


if __name__ == "__main__":
    main()
