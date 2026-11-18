import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from fast import Policy, run, selected
from infer import save
from slow import COMMON, CONTEXT, QUESTION, Judge

OUT = Path("results/context")
CACHE = Path("cache/context_vlm")
SCENES = ("ped2", "avenue")
STREAMS = ("test_cap", "normal_cap", "long_cap")
MODES = ("both", "history", "region", "plain")
REFERENCE = "Train001"
REF_POS = selected(0, 16)


def proposal(maps, top, width, height):
    if maps.shape != (4, 384) or not np.isfinite(maps).all() or not 1 <= top <= 384:
        raise ValueError("need four 16x24 DINO grids and a valid top-k")
    hot = np.zeros_like(maps)
    ix = np.argpartition(maps, -top, axis=1)[:, -top:]
    np.put_along_axis(hot, ix, np.take_along_axis(maps, ix, axis=1), axis=1)
    heat = hot.sum(axis=0).reshape(16, 24)
    kernel = np.ones((6, 8))  # 中心图块权重略高
    kernel[1:-1, 1:-1] += 0.02
    kernel[2:-2, 2:-2] += 0.01
    windows = np.lib.stride_tricks.sliding_window_view(heat, kernel.shape)
    mass = (windows * kernel).sum(axis=(-1, -2))
    y, x = np.unravel_index(mass.argmax(), mass.shape)
    y, x = int(np.clip(y - 1, 0, 8)), int(np.clip(x - 1, 0, 14))
    rect = [
        x * width // 24,
        y * height // 16,
        (x + 10) * width // 24,
        (y + 8) * height // 16,
    ]
    block = maps.reshape(4, 16, 24)[:, y : y + 8, x : x + 10].reshape(4, -1)
    n = min(top, block.shape[1])
    score = np.partition(block, -n, axis=-1)[:, -n:].mean(axis=1)
    return rect, [round(float(s), 3) for s in score]


def sheet(frames, box=None, width=None):
    if len(frames) != 4:
        raise ValueError("four panels required")
    images = [Image.fromarray(f) for f in frames]
    w, h = images[0].size
    out = Image.new("RGB", (2 * w, 2 * h))
    for i, im in enumerate(images):
        if box:
            x0, y0, x1, y1 = box
            ImageDraw.Draw(im).rectangle(
                (x0, y0, x1 - 1, y1 - 1), outline=(255, 192, 0), width=2
            )
        out.paste(im, ((i % 2) * w, (i // 2) * h))
    if width is not None:
        out = out.resize((width, round(width * h / w)), Image.Resampling.LANCZOS)
    return out


def read_images(ds, clip):
    with np.load(Path("cache") / ds / (clip + ".npz")) as f:
        return f["rgb"], f["index"]


def sha(im):
    return hashlib.sha256(im.tobytes()).hexdigest()


class ContextJudge:
    def __init__(self, model, variant, top):
        self.model, self.variant, self.top = model, variant, top
        self.ref = self.clip = None
        CACHE.mkdir(exist_ok=True, parents=True)

    def prepare(self, ds, row, maps):
        with_ref = self.variant in ("both", "history")
        with_roi = self.variant in ("both", "region")
        if (ds, row["clip"]) != self.clip:
            self.clip = (ds, row["clip"])
            self.rgb, self.index = read_images(*self.clip)
        ids = selected(row["a"], row["b"])
        if self.index[ids].tolist() != row["visual"]:
            raise ValueError("RGB and DINO time stamps differ")
        frames = self.rgb[ids]
        h, w = frames.shape[1:3]
        meta = dict(
            dataset=ds,
            clip=row["clip"],
            visual=row["visual"],
            variant=self.variant,
            model=self.model.model_key,
            precision=self.model.precision,
        )
        content, images = [], {}

        def add_image(name, image, label):
            if label:
                content.append(dict(type="text", text=label))
            content.append(dict(type="image"))
            images[name] = image

        if with_ref:
            if self.ref != ds:
                rgb, index = read_images(ds, REFERENCE)
                self.ref = ds
                self.history = sheet(rgb[REF_POS], width=576)
                self.history_ids = index[REF_POS].tolist()
            meta["reference"] = dict(clip=REFERENCE, visual=self.history_ids)
            add_image(
                "history",
                self.history,
                "Historical NORMAL examples from this camera. Use these only as reference. ",
            )
        box = None
        if with_roi:
            box, change = proposal(maps, self.top, w, h)
            meta.update(box=box, change=change)
        label = "CURRENT surveillance frames. " if self.variant != "plain" else ""
        if with_roi:
            label += (
                "The amber box indicates where a change detector suggests looking. "
            )
        add_image("current", sheet(frames, box), label)
        if with_roi:
            x0, y0, x1, y1 = box
            add_image(
                "detail",
                sheet(frames[:, y0:y1, x0:x1], width=640),
                "Magnified view of the same box in the same four CURRENT frames. ",
            )
        if self.variant == "plain":
            prompt = COMMON + CONTEXT[ds] + QUESTION
        else:
            prompt = (
                "Each grid is in time order from top left to bottom right. "
                "Inspect the entire current scene, including small distant objects. "
            )
            if with_ref:
                prompt += "Compare current behavior and objects with the historical normal examples. "
            if with_roi:
                prompt += (
                    f"Local visual change scores relative to memory, including motion, are {change}. "
                    "Larger scores mean more change. The proposal may be wrong. "
                    "Judge the visual evidence, including outside the box. "
                )
            prompt += (
                CONTEXT[ds]
                + "Is there a visible abnormal event in any CURRENT panel? Answer with exactly Yes or No."
            )
        content.append(dict(type="text", text=prompt))
        meta.update(
            content=content,
            images={
                k: dict(size=list(im.size), sha256=sha(im)) for k, im in images.items()
            },
        )
        return meta, images

    def __call__(self, ds, row, maps):
        model = self.model
        before = perf_counter()
        meta, images = self.prepare(ds, row, maps)
        prep_ms = 1000 * (perf_counter() - before)
        if (
            self.variant == "both"
            and row["clip"] == "Test001"
            and row["start"] == dict(ped2=100, avenue=500)[ds]
            and row["size"] == 16
        ):
            directory = OUT / ds / "example"
            directory.mkdir(exist_ok=True, parents=True)
            for name, im in images.items():
                im.save(directory / (name + ".png"))
        key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
        path = CACHE / (key + ".json")
        row["vlm_id"] = key
        row["box"] = meta.get("box")
        if path.exists():
            cached = json.loads(path.read_text())
            if cached["meta"] != meta:
                raise ValueError("context signature mismatch")
            model.hits += 1
            return cached["p"]
        if model.cache_only:
            raise KeyError(f"Missing {self.variant}/{ds}/{row['clip']}/{row['start']}")
        if not model.ready:
            model.load()
        import torch

        tic = perf_counter()
        text = model.proc.apply_chat_template(
            [dict(role="user", content=meta["content"])],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = model.proc(
            text=[text], images=list(images.values()), return_tensors="pt"
        ).to(model.device)
        grids = inputs.image_grid_thw.tolist()
        if len(grids) != len(images):
            raise ValueError("processor dropped an image")
        with torch.inference_mode():
            logits = (
                model.net(**inputs, use_cache=False, logits_to_keep=1)
                .logits[0, -1, model.output_indices]
                .float()
            )
            p = float(logits.softmax(dim=-1)[0].item())
        elapsed = (perf_counter() - tic) * 1000
        if not np.isfinite(p):
            raise ValueError("invalid probability")
        entry = dict(
            meta=meta,
            p=p,
            ids=model.ids,
            logits=logits.tolist(),
            ms=elapsed,
            prep_ms=prep_ms,
            grid_thw=grids,
            input_tokens=int(inputs.input_ids.shape[-1]),
            compact=model.compact,
            gpu=torch.cuda.get_device_name(),
        )
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        model.fresh += 1
        print(
            f"{self.variant} {ds} {row['clip']} {row['start']:4d} p={p:.5f} {elapsed:.0f}ms",
            flush=True,
        )
        return p


def experiment(model, ds, stream, variant, online):
    baseline = json.loads((Path("results") / ds / stream / "fast.json").read_text())
    cfg = Policy(**baseline["policy"])
    keys = json.loads((Path("cache") / ds / "features.json").read_text())["clips"]
    judge = ContextJudge(model, variant, cfg.top)
    rows = run(
        ds, keys, stream.split("_")[0], cfg, judge, write=online, include_maps=True
    )
    for r, ref in zip(rows, baseline["rows"], strict=True):
        fields = ["clip", "start", "stop", "visual", "indices"]
        if not online:
            fields += ["scores", "z", "called", "size"]
        if any(r[k] != ref[k] for k in fields):
            raise ValueError(f"baseline alignment failed {ds} {r['clip']} {r['start']}")
    dest = OUT / ds / stream
    dest.mkdir(parents=True, exist_ok=True)
    name = "online" if online else variant
    existing = dest / (name + ".json")
    if model.cache_only and existing.exists():
        recorded = json.loads(existing.read_text())
        for r, saved in zip(rows, recorded, strict=True):
            if dict(r, ms=0) != dict(saved, ms=0):
                raise ValueError(f"replay mismatch {existing} {r['clip']} {r['start']}")
        print("verified", existing, len(rows), "windows", flush=True)
    else:
        save(dest, name, rows)
    print("fresh / cached", model.fresh, model.hits, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--streams", nargs="+", choices=STREAMS, default=STREAMS)
    parser.add_argument(
        "--variants", nargs="+", choices=(*MODES, "online"), default=(*MODES, "online")
    )
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    model = Judge(cache_only=args.cache_only, compact=args.compact)
    for stream in args.streams:
        for variant in ("both", "online", "history", "region", "plain"):
            if variant not in args.variants or (
                stream != "test_cap" and variant not in ("both", "online")
            ):
                continue
            for ds in args.datasets:
                online = variant == "online"
                experiment(model, ds, stream, "both" if online else variant, online)
