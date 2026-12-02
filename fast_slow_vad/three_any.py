import argparse
import hashlib
import json

import numpy as np
import torch
from PIL import Image

from fast import selected
from three_infer import CACHE, DS, OUT, clips, load_qwen

SYSTEM = "You are a vision anomaly detector."
TASK = (
    "Score whether the image contains {word}. Assign 1.0 if {word} is clearly visible, "
    "even if small or away from the center, and 0.0 if absent. For intermediate cases, "
    "score according to how visible {word} is. "
)
TIME = "The four panels show a sequence in chronological order from top left to bottom right, row by row. "
END = "Output only the score from 0.0 to 1.0 with one decimal place."
VIEWS = ("key", "attention", "temporal")


class Decimal:
    def __init__(self, tok, start):
        ids = [tok.encode(t, add_special_tokens=False) for t in "0123456789."]
        if not all(len(x) == 1 for x in ids):
            raise ValueError("expected one token per digit / decimal point")
        self.digits = [x[0] for x in ids[:-1]]
        self.point = ids[-1][0]
        self.start = start

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.start
        out = torch.full_like(scores, -torch.inf)
        if step == 0:
            out[:, self.digits[:2]] = scores[:, self.digits[:2]]
        elif step == 1:
            out[:, self.point] = 0.0
        elif step == 2:
            out[:, self.digits] = scores[:, self.digits]
            out[input_ids[:, self.start] == self.digits[1], :] = -torch.inf
            out[:, self.digits[0]] = scores[:, self.digits[0]]
        else:
            raise ValueError(step)
        return out


def template(proc, word, view):
    text = TASK.format(word=word) + (TIME if view == "temporal" else "") + END
    chat = [
        dict(role="system", content=SYSTEM),
        dict(role="user", content=[dict(type="image"), dict(type="text", text=text)]),
    ]
    return proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def query(model, batch):
    b = model.proc(
        text=[r[1] for r in batch],
        images=[Image.fromarray(r[2]) for r in batch],
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    width = b.input_ids.shape[1]
    grammar = Decimal(model.proc.tokenizer, width)
    output = model.net.generate(
        **b,
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
        logits_processor=[grammar],
        pad_token_id=model.proc.tokenizer.pad_token_id,
    )
    answers = model.proc.tokenizer.batch_decode(
        output[:, width:].cpu(), skip_special_tokens=True
    )
    if any(a not in {f"{i / 10:.1f}" for i in range(11)} for a in answers):
        raise ValueError(answers)
    return list(zip([float(a) for a in answers], b.attention_mask.sum(1).tolist()))


def infer(ds, model, batch, offset, step, first=1):
    dest = OUT / ds / "any"
    dest.mkdir(parents=True, exist_ok=True)
    for ci, (clip, rows, rgb, source) in enumerate(clips(ds)):
        if ci + 1 < first or ci % step != offset:
            continue
        with np.load(CACHE / ds / (clip + "_views.npz")) as f:
            meta = json.loads(str(f["meta"]))
            assert meta["source"] == source and meta["visual"] == [
                r["visual"] for r in rows
            ]
            keys, patches, views = f["keys"], f["patches"], f["views"]
            dependency = str(f["signature"])
        words = meta["words"]
        prompts = [
            [template(model.proc, word, view) for view in VIEWS] for word in words
        ]
        config = dict(
            model=model.model_key,
            views=VIEWS,
            words=words,
            prompts=prompts,
            source=dependency,
            decoding="greedy-decimal-v1",
        )
        signature = hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest()
        target = dest / (clip + ".json")
        if (
            target.is_file()
            and json.loads(target.read_text())["signature"] == signature
        ):
            continue
        tasks = [[], []]
        for i, r in enumerate(rows):
            frames = rgb[selected(r["a"], r["b"])]
            for j in range(len(words)):
                for v, img in enumerate([frames[keys[i, j]], *views[i, j]]):
                    tasks[int(v != 0)].append(((i, j, v), prompts[j][v], img))
        scores = np.full((len(rows), len(words), 3), np.nan)
        tokens = np.zeros_like(scores, dtype=int)
        for group in tasks:
            for start in range(0, len(group), batch):
                chunk = group[start : start + batch]
                for (index, _, _), (score, n) in zip(
                    chunk, query(model, chunk), strict=True
                ):
                    scores[index] = score
                    tokens[index] = n
        assert np.isfinite(scores).all() and (tokens > 0).all()
        result = dict(
            signature=signature,
            config=config,
            visual=meta["visual"],
            keys=keys.tolist(),
            patches=patches.tolist(),
            scores=scores.tolist(),
            input_tokens=tokens.tolist(),
        )
        path = target.with_suffix(".tmp")
        path.write_text(json.dumps(result, indent=1) + "\n")
        path.replace(target)
        print(
            ds,
            clip,
            len(rows),
            scores.size,
            "queries",
            tokens.sum(),
            "input tokens",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DS, default=DS)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--first", type=int, default=1, help="first video, one-based")
    args = parser.parse_args()
    if not 0 <= args.offset < args.step:
        parser.error("offset must be in [0, step)")
    qwen = load_qwen()
    for dataset in args.datasets:
        infer(dataset, qwen, args.batch, args.offset, args.step, args.first)
