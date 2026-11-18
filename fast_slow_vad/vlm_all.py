import argparse
import json
from pathlib import Path

import numpy as np

from context_infer import SCENES, ContextJudge
from fast import chunks, selected
from frames import sample_indices
from infer import save
from slow import Judge

OUT = Path("results/vlm_all")
VARIANTS = ("plain", "history")


def all_windows(ds):
    root = Path("cache") / ds
    files = sorted(root.glob("Test[0-9][0-9][0-9].npz"))
    if not files:
        raise FileNotFoundError(f"no test frames for {ds}")
    for file in files:
        with np.load(file) as data:
            n, fps, idx = int(data["n"]), int(data["fps"]), data["index"]
        if not np.array_equal(idx, sample_indices(n, fps)):
            raise ValueError(f"inconsistent timestamps in {file}")
        for a, b in chunks(len(idx)):
            yield dict(
                clip=file.stem,
                a=a,
                b=b,
                fps=fps,
                start=int(idx[a]),
                stop=int(idx[b]) if b < len(idx) else n,
                indices=idx[a:b].tolist(),
                visual=idx[selected(a, b)].tolist(),
                called=True,
                written=False,
            )
