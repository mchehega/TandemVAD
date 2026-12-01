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
