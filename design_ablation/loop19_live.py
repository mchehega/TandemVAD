import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from transformers import (
    AutoProcessor,
    CLIPVisionModel,
    Qwen2_5_VLForConditionalGeneration,
)

from ccf_vad.config import load_config
from loop17_extract import ROOT, scaled
from loop18_features import OUT as PRIOR, TEST
from loop18_judge import QUESTION
from loop19_policy import OUT, Policy


class Detector:
    def __init__(self):
        metadata = json.loads((PRIOR / "bank.json").read_text())
        self.threshold = metadata["threshold"]
        self.clip = (
            CLIPVisionModel.from_pretrained(
                "openai/clip-vit-base-patch16", local_files_only=True
            )
            .eval()
            .cuda()
        )
        frames = []
        self.references = []
        for video, index in metadata["sources"]:
            assert video.startswith("training") and 1 <= int(video[-2:]) <= 12
            path = ROOT / "ped2/training/frames" / video[-2:] / f"{index:03d}.jpg"
            frame = read_rgb(path)
            frames.append(frame)
            self.references.append(Image.fromarray(frame).resize((336, 224)))
        bank = torch.cat(
            [
                self.encode(np.stack(frames[start : start + 48]))
                for start in range(0, len(frames), 48)
            ]
        )
        self.bank = bank.permute(1, 2, 0).contiguous()
        path = load_config()["paths"]["qwen_model"]
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path, torch_dtype=torch.bfloat16, local_files_only=True
            )
            .eval()
            .cuda()
        )
        tokens = [
            self.proc.tokenizer.encode(word, add_special_tokens=False)
            for word in ("Yes", "No")
        ]
        assert all(len(token) == 1 for token in tokens)
        self.weights = (
            self.model.lm_head.weight[[token[0] for token in tokens]].detach().float()
        )
        question = (
            "The first image is a normal reference from this camera. The second is current. "
            + QUESTION
        )
        content = [
            {"type": "image"},
            {"type": "image"},
            {"type": "text", "text": question},
        ]
        self.prompt = self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.inspect(frames[0])
        self.judge(0, frames[0])

    @torch.inference_mode()
    def encode(self, rgb):
        batch = torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2).float() / 255
        inputs = scaled(
            batch,
            (224, 224),
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        )
        tokens = self.clip(inputs).last_hidden_state[:, 1:]
        grid = tokens.transpose(1, 2).reshape(len(batch), 768, 14, 14)
        pooled = functional.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)
        return functional.normalize(pooled, dim=-1)

    @torch.inference_mode()
    def inspect(self, frame):
        current = self.encode(frame[None])
        similarities = torch.bmm(current.transpose(0, 1), self.bank).squeeze(1)
        distances = 1 - similarities.amax(dim=1)
        return float(distances.topk(4).values.mean()), int(
            similarities.mean(0).argmax()
        )

    @torch.inference_mode()
    def judge(self, ref, frame):
        started = time.monotonic()
        current = Image.fromarray(frame).resize((336, 224))
        batch = self.proc(
            text=[self.prompt],
            images=[self.references[ref], current],
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        hidden = self.model.model(**batch, use_cache=False)[0][:, -1, :].float()
        scores = functional.linear(hidden, self.weights)
        margin = float(scores[0, 0] - scores[0, 1])
        return margin, (time.monotonic() - started) * 1000


def read_rgb(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise OSError(path)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def stream(detector, worker, name, paths, fps, output):
    state = Policy(detector.threshold)
    pending = None
    records = []
    started = time.monotonic()
    with (output / (name + ".jsonl")).open("w") as log:
        for index, path in enumerate(paths):
            deadline = started + index / fps
            time.sleep(max(0, deadline - time.monotonic()))
            frame = read_rgb(path)
            score, reference = detector.inspect(frame)
            answer, latency, source = None, None, None
            if pending is not None and pending.done():
                answer, latency = pending.result()
                state.receive(index, answer > 0)
                source = sent
                pending = None
            query = pending is None and state.request(index, score)
            if query:
                sent = index
                pending = worker.submit(detector.judge, reference, frame)
            alarm = state.alarm(index, score)
            record = dict(
                index=index,
                score=score,
                ref=reference,
                query=query,
                answer=answer,
                source=source,
                judge_ms=latency,
                alarm=alarm,
                output_ms=(time.monotonic() - deadline) * 1000,
            )
            print(json.dumps(record), file=log, flush=True)
            records.append(record)
            if alarm and (index == 0 or not records[-2]["alarm"]):
                print("ALARM", name, index, flush=True)
    if pending is not None:
        pending.result()
    print(
        "completed",
        name,
        len(records),
        round(time.monotonic() - started, 3),
        flush=True,
    )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument(
        "--frames", type=Path, help="Numbered JPEG frames in order, from this camera"
    )
    parser.add_argument("--output", type=Path, default=OUT / "live")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("fps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    started = time.monotonic()
    detector = Detector()
    stats = dict(
        fps=args.fps,
        load_seconds=time.monotonic() - started,
        gpu=torch.cuda.get_device_name(),
    )
    sources = (
        {"input": args.frames}
        if args.frames
        else {video: ROOT / "ped2/testing/frames" / video[-2:] for video in TEST}
    )
    records = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        for name, folder in sources.items():
            paths = sorted(folder.glob("*.jpg"), key=lambda path: int(path.stem))
            if not paths:
                raise ValueError(f"No frames in {folder}")
            records.extend(stream(detector, worker, name, paths, args.fps, args.output))
    stats.update(
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        frames=len(records),
        missed=sum(row["output_ms"] > 1000 / args.fps for row in records),
    )
    for field in ("judge_ms", "output_ms"):
        values = [row[field] for row in records if row[field] is not None]
        stats[field] = (
            np.percentile(values, [50, 95, 99, 100]).tolist() if values else []
        )
    print(stats, flush=True)
    (args.output / "runtime.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
