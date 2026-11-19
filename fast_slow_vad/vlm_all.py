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


def infer_all(ds, variant, model):
    if variant not in VARIANTS:
        raise ValueError(variant)
    history = ContextJudge(model, "history", top=None) if variant == "history" else None
    rows = []
    fresh, hits = model.fresh, model.hits
    print("start", ds, variant, flush=True)
    for row in all_windows(ds):
        row["p"] = history(ds, row, None) if history else model(ds, row)
        rows.append(row)
    assert (model.fresh - fresh) + (model.hits - hits) == len(rows)
    dest = OUT / ds
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / (variant + ".json")
    if model.cache_only and target.exists():
        if json.loads(target.read_text()) != rows:
            raise ValueError(f"cached replay differs from {target}")
    else:
        save(dest, variant, rows)
    print(
        "done",
        ds,
        variant,
        "windows",
        len(rows),
        "new",
        model.fresh - fresh,
        "cached",
        model.hits - hits,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    model = Judge(cache_only=args.cache_only, compact=args.compact)
    for variant in args.variants:
        for ds in args.datasets:
            infer_all(ds, variant, model)
    print("totals", model.fresh, "new", model.hits, "cached", flush=True)
