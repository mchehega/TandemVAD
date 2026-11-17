import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from fast import selected

COMMON = (
    "These are four consecutive surveillance frames in time order, top left to bottom right. "
    "Inspect the entire scene, including small distant objects. "
)
CONTEXT = {
    "ped2": (
        "This path is for pedestrians only. People walking are normal. A bicycle, skateboard, "
        "skates, cart, or motor vehicle traveling on the path is abnormal. "
    ),
    "avenue": (
        "This is a pedestrian walkway. Walking, waiting and standing are normal. Running, "
        "jumping, throwing or dropping objects, unusual gestures, fighting, falling, "
        "riding a vehicle or moving against the pedestrian flow are abnormal. "
    ),
}
QUESTION = (
    "Is there a visible abnormal event in any panel? Answer with exactly Yes or No."
)


class Judge:
    def __init__(
        self,
        device="cuda",
        model="models/qwen3-vl-8b",
        cache_only=False,
        split=False,
        compact=False,
    ):
        self.root = Path("cache/vlm")
        self.root.mkdir(parents=True, exist_ok=True)
        self.device = "cuda:0" if device == "cuda" else device
        self.model = Path(model)
        self.precision = "bf16" if device.startswith("cuda") else "fp32"
        self.model_key = hashlib.sha256(
            (self.model / "config.json").read_bytes()
            + (self.model / "model.safetensors.index.json").read_bytes()
            + self.model.resolve().name.encode()
        ).hexdigest()
        self.resident = 36
        self.compact = compact
        self.split = split
        self.ready = False
        self.cache_only = cache_only
        self.fresh = self.hits = 0
        self.keys = {}
        self.last = None

    def load(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        torch.set_num_threads(4 if self.device.startswith("cuda") else 12)
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        mapping = {"": self.device}
        if self.compact:
            if self.split or not self.device.startswith("cuda"):
                raise ValueError("compact mode requires one GPU")
            mapping = {"": "cpu"}
        if self.device.startswith("cuda"):
            devices = (
                [(0, 14400), (1, 7000)]
                if self.split
                else [(self.device, 16100 if self.compact else 18500)]
            )
            for dev, limit in devices:
                free, total = torch.cuda.mem_get_info(dev)
                if self.compact:
                    limit = min(limit, int(free / 1024**2) - 1800)
                    self.resident = (
                        36 if limit >= 16100 else min(35, (limit - 3200) // 390)
                    )
                    if self.resident < 1:
                        raise RuntimeError(
                            "insufficient GPU headroom for the visual encoder"
                        )
                    print(
                        "GPU limit MiB",
                        limit,
                        "resident decoder layers",
                        self.resident,
                        flush=True,
                    )
                if free < (limit + 500) * 1024**2:
                    raise RuntimeError(
                        f"insufficient GPU headroom on {dev} ({free / 1024**2:.0f} MiB free)"
                    )
                torch.cuda.set_per_process_memory_fraction(
                    min(1.0, limit * 1024**2 / total), dev
                )
            if self.split:
                mapping = {
                    "model.visual": 0,
                    "model.language_model.embed_tokens": 0,
                    "model.language_model.rotary_emb": 0,
                    "model.language_model.norm": 1,
                    "lm_head": 1,
                }
                mapping.update(
                    {
                        f"model.language_model.layers.{i}": int(i >= 24)
                        for i in range(36)
                    }
                )
        t = perf_counter()
        self.proc = AutoProcessor.from_pretrained(self.model, local_files_only=True)
        self.net = (
            Qwen3VLForConditionalGeneration.from_pretrained(
                self.model,
                dtype=dtype,
                attn_implementation="sdpa",
                device_map=mapping,
                local_files_only=True,
            )
            .eval()
            .requires_grad_(False)
        )
        ids = [
            self.proc.tokenizer.encode(t, add_special_tokens=False)
            for t in ("Yes", "No")
        ]
        if any(len(i) != 1 for i in ids):
            raise RuntimeError("answers are not single tokens")
        self.ids = [i[0] for i in ids]
        self.output_indices = self.ids
        if self.compact:
            head = self.net.lm_head
            assert head.bias is None
            pair = torch.nn.Linear(
                head.in_features, 2, bias=False, dtype=head.weight.dtype
            )
            pair.weight = torch.nn.Parameter(
                head.weight[self.ids].clone(), requires_grad=False
            )
            self.net.lm_head = pair  # 只计算两个答案的分数
            self.output_indices = [0, 1]
            table = self.net.model.language_model.embed_tokens

            class Lookup(torch.nn.Module):  # 仅把用到的词向量传入显存
                def forward(self, input_ids):
                    return table(input_ids.cpu()).to(input_ids.device)

            self.net.model.language_model.embed_tokens = Lookup()
            from accelerate import cpu_offload

            self.net.model.visual.to(self.device)
            text = self.net.model.language_model
            text.rotary_emb.to(self.device)
            text.norm.to(self.device)
            pair.to(self.device)
            for i, layer in enumerate(text.layers):
                if i < self.resident:
                    layer.to(self.device)
                else:
                    cpu_offload(layer, execution_device=torch.device(self.device))
            self.net.eval()
        self.ready = True
        print(
            "model ready",
            self.device,
            self.precision,
            self.ids,
            f"{perf_counter() - t:.2f}s",
            flush=True,
        )

    def __call__(self, dataset, row):
        clip = row["clip"]
        if dataset not in self.keys:
            self.keys[dataset] = json.loads(
                (Path("cache") / dataset / "features.json").read_text()
            )["clips"]
        prompt = COMMON + CONTEXT[dataset] + QUESTION
        meta = dict(
            dataset=dataset,
            clip=clip,
            visual=row["visual"],
            prompt=prompt,
            grid="2x2-v1",
            data=self.keys[dataset][clip]["key"],
            model=self.model_key,
            precision=self.precision,
        )
        key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
        dest = self.root / (key + ".json")
        if dest.exists():
            self.hits += 1
            entry = json.loads(dest.read_text())
            if entry["meta"] != meta:
                raise ValueError("cache signature mismatch")
            row["vlm_id"] = key
            return entry["p"]
        if self.cache_only:
            raise KeyError(f"missing {dataset}/{clip}/{row['a']} in cache")
        if not self.ready:
            self.load()
        import torch

        if self.last != (dataset, clip):
            with np.load(Path("cache") / dataset / (clip + ".npz")) as f:
                self.rgb = f["rgb"]
            self.last = dataset, clip
        tic = perf_counter()
        frames = self.rgb[selected(row["a"], row["b"])]
        grid = np.concatenate(
            [np.concatenate(frames[:2], axis=1), np.concatenate(frames[2:], axis=1)],
            axis=0,
        )
        image = Image.fromarray(grid)
        chat = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }
        ]
        text = self.proc.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        inputs = self.proc(text=[text], images=[image], return_tensors="pt").to(
            self.device
        )
        with torch.inference_mode():
            logits = (
                self.net(**inputs, use_cache=False, logits_to_keep=1)
                .logits[0, -1, self.output_indices]
                .float()
            )
            prob = float(logits.softmax(dim=-1)[0].item())
        elapsed = (perf_counter() - tic) * 1000
        if not np.isfinite(prob):
            raise ValueError("invalid probability")
        entry = dict(
            meta=meta,
            p=prob,
            ids=self.ids,
            logits=logits.tolist(),
            input_tokens=inputs.input_ids.shape[1],
            ms=elapsed,
            split=self.split,
            compact=self.compact,
            resident=self.resident,
            gpu=torch.cuda.get_device_name()
            if self.device.startswith("cuda")
            else "CPU",
        )
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(dest)
        row["vlm_id"] = key
        self.fresh += 1
        print(
            f"{dataset} {clip} {row['start']:4d} p={prob:.5f} {elapsed:.0f}ms",
            flush=True,
        )
        return prob
