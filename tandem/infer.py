import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "fast_slow_vad"
sys.path.insert(0, str(ENGINE))


def route(dataset, out, device):
    from extract import extract
    from r7_replay import BUDGET, CAL, SEED, Features, Policy, Router, load_clip, run

    motion = json.loads((out / dataset / "motion.json").read_text())["videos"]
    extract(dataset, device=device, threads=3 if device == "cuda" else 8)
    budget, count = BUDGET[dataset]
    keys = json.loads((Path("cache") / dataset / "features.json").read_text())["clips"]
    reference = np.concatenate([load_clip(dataset, key)[0][:24] for key in SEED])
    config = Policy(cap=True, cooldown=4)
    normal = run(
        dataset, SEED + CAL, "normal", config, route_window=Features(reference)
    )
    rows = run(
        dataset,
        keys,
        "test",
        config,
        route_window=Router(reference, normal, count, budget),
    )
    assert len(rows) == count and sum(row["called"] for row in rows) == budget
    for row in rows:
        assert max(row["visual"]) < row["stop"]
        row["skip"] = bool(  # 只看窗口末帧是否已报警
            row["called"] and motion[row["clip"]]["independent"][row["stop"] - 1]
        )
    (out / dataset / "routes.json").write_text(json.dumps(rows, allow_nan=False))
    print(dataset, "selected", budget, "skipped", sum(row["skip"] for row in rows))


def judge(datasets, out):
    import context_infer
    from r7_replay import ContextJudge, Judge

    model = Judge()
    model.load()
    review = ContextJudge(model, "history", None)
    for dataset in datasets:
        dest = out / dataset
        rows = json.loads((dest / "routes.json").read_text())
        context_infer.CACHE = dest / "votes"
        context_infer.CACHE.mkdir(exist_ok=False)  # 重新计时，禁用旧缓存
        for skipped in (False, True):
            for row in rows:
                if not row["called"] or row["skip"] != skipped:
                    continue
                started = time.perf_counter()
                row["p"] = review(dataset, row, None)
                torch.cuda.synchronize()
                row["review_ms"] = (time.perf_counter() - started) * 1000
                info = json.loads(
                    (context_infer.CACHE / (row["vlm_id"] + ".json")).read_text()
                )
                row["tokens"] = info["input_tokens"]
                print(
                    dataset,
                    row["clip"],
                    row["start"],
                    skipped,
                    row["p"],
                    row["review_ms"],
                    flush=True,
                )
        (dest / "votes.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "第 2、3 步（GPU）：route 提取 DINOv2 特征并在线选窗；judge 对选中的窗口调用 Qwen3-VL-8B 并记录实测耗时。\n"
            "\n"
            "权重放在 fast_slow_vad/models/ 下，见根目录 README。judge 会先处理保留的窗口，再为消融补跑被跳过的窗口。\n"
        )
    )
    parser.add_argument("step", choices=("route", "judge"))
    parser.add_argument("datasets", nargs="+", choices=("ped2", "avenue"))
    parser.add_argument(
        "--device",
        default="cuda",
        choices=("cuda", "cpu"),
        help="route 可在 CPU 上运行，judge 需要 GPU",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    out = args.out.resolve()
    os.chdir(ENGINE)
    if args.step == "route":
        for name in args.datasets:
            route(name, out, args.device)
    else:
        judge(args.datasets, out)
