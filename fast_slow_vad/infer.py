import argparse
import json
from pathlib import Path

from fast import Policy, rescore, run, uniform
from slow import Judge


def save(directory, name, rows):
    dest = directory / (name + ".json")
    dest.with_suffix(".tmp").write_text(json.dumps(rows, indent=1) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    print(
        directory,
        name,
        "calls",
        sum(r["called"] for r in rows),
        "writes",
        sum(r["written"] for r in rows),
        flush=True,
    )


def experiment(dataset, name, judge):
    root = Path("results") / dataset / name
    fast = json.loads((root / "fast.json").read_text())
    rows = fast["rows"]
    keys = json.loads((Path("cache") / dataset / "features.json").read_text())["clips"]
    fixed = rescore(
        dataset, rows, {i for i, r in enumerate(rows) if r["called"]}, judge
    )
    save(root, "fixed", fixed)
    equal = rescore(
        dataset, rows, uniform(len(rows), sum(r["called"] for r in fixed)), judge
    )
    save(root, "uniform", equal)
    online = run(
        dataset, keys, name.split("_")[0], Policy(**fast["policy"]), judge, write=True
    )
    save(root, "online", online)
    online_equal = rescore(
        dataset, rows, uniform(len(rows), sum(r["called"] for r in online)), judge
    )
    save(root, "uniform_online", online_equal)
    if name.endswith("_cap"):
        strict_policy = Policy(**dict(fast["policy"], normal_gate=0.01))
        strict = run(
            dataset, keys, name.split("_")[0], strict_policy, judge, write=True
        )
        save(root, "strict", strict)
        strict_equal = rescore(
            dataset, rows, uniform(len(rows), sum(r["called"] for r in strict)), judge
        )
        save(root, "uniform_strict", strict_equal)
    print("cumulative new/cache", judge.fresh, judge.hits, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["ped2", "avenue"])
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["test", "test_cap", "long", "long_cap", "normal", "normal_cap"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument(
        "--split",
        action="store_true",
        help="spread BF16 layers across two visible GPUs",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="CPU embedding lookup and two rows of the LM head on GPU",
    )
    a = parser.parse_args()
    judge = Judge(a.device, cache_only=a.cache_only, split=a.split, compact=a.compact)
    for mode in a.modes:
        experiment(a.dataset, mode, judge)
