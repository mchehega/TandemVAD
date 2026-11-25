import json
from pathlib import Path

import numpy as np

from fast import chunks, selected
from paper_scores import CAL, CONTROL, ROOT

BUDGET = {"ped2": (22, 99), "avenue": (40, 303)}
BASELINES = ("street_fg", "anomalydino")
ROUNDS = ("r1_route", "r2_bank", "r3_motion", "r4_joint")


def top_mean(x, k):
    return np.partition(x, -k, axis=1)[:, -k:].mean(axis=1)


def trailing(x, width):
    return np.array([x[max(0, i + 1 - width) : i + 1].mean() for i in range(len(x))])


def channels(arr):
    g, local, motion = (arr[k] for k in ("global_d", "local_d", "motion"))
    return dict(
        street_fg=arr["street"],
        anomalydino=top_mean(g, max(1, int(g.shape[1] * 0.01))),
        r2_bank=trailing(top_mean(local + 0.2 * motion, 10), 3),
        r4_joint=top_mean(g * local * motion, 30),
        semantic=top_mean(g, 10),
        location=top_mean(local, 10),
        change=top_mean(motion, 10),
    )


def scores(ds, split):
    old_root = Path("results") / ds
    old_test = json.loads((old_root / "test_cap/fast.json").read_text())["rows"]
    old_norm = json.loads((old_root / "normal_cap/fast.json").read_text())["rows"]
    prev = {(r["clip"], r["a"]): r for r in old_test + old_norm}
    test = sorted(set(r["clip"] for r in old_test))
    if split in ("dev", "check"):
        test = [k for k in test if int(k[4:]) % 2 == int(split == "dev")]
    elif split == "control":
        test = list(CONTROL)
    elif split != "test":
        raise ValueError(split)
    cal, stream, references = [], [], {}
    for clip in list(CAL) + test:
        with np.load(ROOT / ds / f"{clip}.npz") as arr:
            raw = channels(arr)
            index, n, fps = arr["index"], int(arr["length"]), int(arr["fps"])
        if clip in CAL:
            references[clip] = raw
        for a, b in chunks(len(index)):
            prior = prev[clip, a]
            assert prior["indices"] == index[a:b].tolist()
            row = dict(
                clip=clip,
                a=a,
                b=b,
                start=int(index[a]),
                stop=int(index[b]) if b < len(index) else n,
                fps=fps,
                indices=index[a:b].tolist(),
                visual=index[selected(a, b)].tolist(),
                r1_route=np.array(prior["scores"]),
                original=prior["called"],
            )
            for name, values in raw.items():
                row[name] = values[a:b]
            (cal if clip in CAL else stream).append(row)
    for name in ("semantic", "location", "change"):
        reference = np.concatenate(
            [v[name][int(name == "change") :] for v in references.values()]
        )
        mu, sd = np.median(reference), max(float(np.std(reference)), 1e-6)
        for row in cal + stream:
            row[name] = (row[name] - mu) / sd
    for row in cal + stream:
        app = (row["location"] + row["semantic"]) * 0.5
        v = 0.5 * (app + row["change"])
        if not row["a"]:
            v[0] = app[0]  # 首帧没有运动信息
        row["r3_motion"] = v
    return cal, stream


def pool(rows, name):
    return np.array([np.max(r[name]) for r in rows])


def choose(values, clips, calibration, budget):
    n = len(values)
    if len(clips) != n or not 0 <= budget <= n or not len(calibration):
        raise ValueError("invalid stream or budget")
    prior = list(calibration[-16:])
    mask = np.zeros(n, bool)
    used, last = 0, -10
    for i, (v, clip) in enumerate(zip(values, clips, strict=True)):
        if not np.isfinite(v):
            raise ValueError("invalid observation")
        if i and clips[i - 1] != clip:
            last = -10
        debt = (i + 1) * budget / n - used  # 超支时调低后续调用率
        tail = np.mean(np.asarray(prior) >= v)
        rate = min(1.0, budget / n * np.exp(np.clip(0.7 * debt, -5, 5)))
        eligible = i - last >= 4 and debt > -1 and tail < rate
        if used < budget and (eligible or budget - used == n - i):
            mask[i], last = True, i
            used += 1
        prior = prior[-39:] + [v]
    assert used == budget
    return mask


def route(cal, rows, name, budget):
    return choose(pool(rows, name), [r["clip"] for r in rows], pool(cal, name), budget)


def fast_decisions(cal, rows, name):
    threshold = float(
        np.quantile(np.concatenate([r[name] for r in cal]), 0.99, method="higher")
    )
    flags = np.array(
        [np.count_nonzero(r[name] > threshold) > len(r[name]) / 2 for r in rows]
    )
    return threshold, flags
