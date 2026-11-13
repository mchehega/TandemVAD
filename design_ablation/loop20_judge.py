import hashlib
import json
import time

import cv2
import numpy as np
import torch
from PIL import Image

from loop17_extract import dataset
from loop18_features import TEST
from loop19_live import Detector, read_rgb
from loop19_policy import Policy, OUT as LIVE
from loop20_motion import OUT, LAGS, tracks

TASK = (
    "This is a pedestrian walkway. Inspect the moving subject near the center. "
    "Look for rolling or gliding rather than alternating steps. "
    "Is the subject riding or using wheeled transport? Answer only Yes or No."
)
ORDERS = {
    "ordered": [3, 2, 1, 0],
    "reverse": [0, 1, 2, 3],
    "shuffled": [2, 0, 3, 1],
    "single": [0],
}


def crops(frames, index, trajectory):
    result = []
    for lag, (horizontal, vertical) in zip(LAGS, trajectory):
        left = int(np.clip(round(horizontal) - 32, 0, 296))
        top = int(np.clip(round(vertical) - 24, 0, 176))
        crop = frames[index - lag][top : top + 64, left : left + 64]
        result.append(Image.fromarray(crop).resize((224, 224)))
    return result


@torch.inference_mode()
def ask(detector, images):
    started = time.monotonic()
    prefix = "These views are in time order. " if len(images) > 1 else ""
    content = [{"type": "image"} for _ in images] + [
        {"type": "text", "text": prefix + TASK}
    ]
    prompt = detector.proc.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    batch = detector.proc(text=[prompt], images=images, return_tensors="pt").to("cuda")
    hidden = detector.model.model(**batch, use_cache=False)[0][:, -1, :].float()
    scores = torch.nn.functional.linear(hidden, detector.weights)
    margin = float(scores[0, 0] - scores[0, 1])
    assert np.isfinite(margin)
    return margin, (time.monotonic() - started) * 1000


def schedule(appearance, motion):
    state = Policy(0)
    return np.array(
        [
            state.request(index, bool(trigger))
            for index, trigger in enumerate(appearance | motion)
        ]
    )


def predict(requests, yes, delay=1):
    state = Policy(0)
    alarm = np.zeros_like(requests)
    for index in range(len(alarm)):
        if index >= delay and requests[index - delay]:
            state.receive(index, yes[index - delay])
        alarm[index] = state.alarm(index, 0)
    return np.stack((alarm, requests))


def main():
    cv2.setNumThreads(4)
    torch.set_num_threads(2)
    motion = np.load(OUT / "motion.npz")
    threshold = json.loads((OUT / "motion.json").read_text())["threshold"]
    detector = Detector()
    files = dict(dataset())
    rng = np.random.default_rng(20)
    predictions, logs = {}, {}
    for name in TEST:
        old = [
            json.loads(line)
            for line in (LIVE / "live" / (name + ".jsonl")).read_text().splitlines()
        ]
        frames = [read_rgb(path) for path in files[name]]
        appearance = np.array([row["score"] > detector.threshold for row in old])
        active = motion[name][:, 0] > threshold
        assert not active[: max(LAGS)].any() and len(frames) == len(active) == len(old)
        baseline = schedule(appearance, np.zeros_like(active))
        assert np.array_equal(baseline, [row["query"] for row in old])
        joint = schedule(appearance, active)
        local = joint & ~appearance
        motion_only = schedule(np.zeros_like(active), active)
        margins = {mode: np.zeros(len(frames)) for mode in [*ORDERS, "random", "full"]}
        records = []
        for index in np.flatnonzero(baseline | joint | motion_only):
            record = dict(index=int(index))
            if baseline[index] or joint[index]:
                record["full"] = detector.judge(old[index]["ref"], frames[index])
            if local[index] or motion_only[index]:
                path = motion[name][index, 4:].reshape(-1, 2)
                images = crops(frames, index, path)
                record["ordered"] = ask(detector, images[::-1])
                if local[index]:
                    for mode, order in ORDERS.items():
                        if mode != "ordered":
                            record[mode] = ask(
                                detector, [images[slot] for slot in order]
                            )
                    gray = [
                        cv2.cvtColor(frames[index - lag], cv2.COLOR_RGB2GRAY)
                        for lag in LAGS
                    ]
                    _, paths = tracks(gray)
                    random_path = paths[rng.integers(len(paths))]
                    record["random"] = ask(
                        detector, crops(frames, index, random_path)[::-1]
                    )
            for mode in margins:
                if mode in record:
                    margins[mode][index] = record[mode][0]
            records.append(record)
        logs[name] = records
        full = margins["full"] > 0
        variants = dict(
            baseline=predict(baseline, full),
            full=predict(joint, full),
            motion_raw=predict(motion_only, active),
            motion_judged=predict(motion_only, margins["ordered"] > 0),
            bypass=predict(joint, full | local),
        )
        for mode in [*ORDERS, "random"]:
            decisions = np.where(local, margins[mode] > 0, full)
            variants[mode] = predict(joint, decisions)
            if mode == "ordered":
                variants["ordered_d2"] = predict(joint, decisions, delay=2)
        for mode, result in variants.items():
            predictions[name + "_" + mode] = result
        predictions[name + "_local"] = local
        print(name, "complete", flush=True)
    np.savez_compressed(OUT / "predictions.npz", **predictions)
    (OUT / "answers.json").write_text(json.dumps(logs, indent=1, allow_nan=False))
    frozen = [
        OUT / name
        for name in ("motion.json", "motion.npz", "predictions.npz", "answers.json")
    ]
    frozen.extend(
        OUT.parent / name
        for name in ("loop20_motion.py", "loop20_judge.py", "loop20_protocol.md")
    )
    (OUT / "freeze.json").write_text(
        json.dumps(
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in frozen
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
