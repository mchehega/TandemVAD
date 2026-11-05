import hashlib
import json
from pathlib import Path

import numpy as np
from loop18_features import OUT, WORK, CAL, TEST, aggregate


def run(distances, pairwise, verdict, threshold, delay, triggered=True, update=False):
    length = len(distances)
    alarm = np.zeros(length, dtype=bool)
    query = np.zeros_like(alarm)
    writes = np.zeros_like(alarm)
    state = distances.copy()
    for index in range(length):
        if triggered and aggregate(state[index]) <= threshold:
            continue
        query[index] = True
        arrival = index + delay
        assert np.isfinite(verdict[index])
        if arrival >= length:
            continue
        if verdict[index] > 0:
            alarm[arrival] = True
        elif update:
            writes[index] = True
            cells = np.argsort(distances[index])[-4:]
            future = slice(arrival + 1, length)
            state[future, cells] = np.minimum(
                state[future, cells], pairwise[future, :, index][:, cells]
            )
    return np.stack([alarm, query, writes])


def check():
    distances = np.ones((10, 49))
    distances[:, :4] = 4
    pairwise = np.zeros((10, 49, 10))
    verdict = np.ones(10)
    verdict[0] = -1
    immediate = run(distances, pairwise, verdict, 2.0, 0, update=True)
    delayed = run(distances, pairwise, verdict, 2.0, 2, update=True)
    assert immediate[1].sum() == 1 and not immediate[0].any()
    assert np.flatnonzero(delayed[1]).tolist() == [0, 1, 2]
    assert np.flatnonzero(delayed[0]).tolist() == [3, 4]


def main():
    check()
    local = np.load(OUT / "local.npz")
    meta = json.loads((OUT / "bank.json").read_text())
    threshold = meta["threshold"]
    assert np.isclose(
        threshold,
        np.quantile(
            np.concatenate([aggregate(local[name + "_dist"]) for name in CAL]), 0.99
        ),
    )
    assert all(
        name in [f"training{num:02}" for num in range(1, 13)]
        for name, index in meta["sources"]
    )
    controls = np.load(OUT / "controls.npz")
    cutoffs = [
        np.quantile(np.concatenate([controls[name + str(mode)] for name in CAL]), 0.99)
        for mode in range(2)
    ]
    print("Calibrated thresholds", cutoffs)
    rng = np.random.default_rng(1802)
    cache = {}
    for video in TEST:
        distances = local[video + "_dist"]
        pairwise = np.load(WORK / (video + ".npy"))
        with np.load(OUT / "answers" / (video + ".npz")) as data:
            logits = data["logits"]
            triggered = data["triggers"]
        assert logits.shape == (len(distances), 2, 2, 2)
        assert (
            np.isfinite(logits[:, 0]).all() and np.isfinite(logits[triggered, 1]).all()
        )
        assert np.array_equal(triggered, aggregate(distances) > threshold)
        margin = logits[..., 0] - logits[..., 1]
        random_calls = rng.permutation(triggered)
        for delay in (0, 5):
            prefix = f"{video}_d{delay}_"
            cache[prefix + "small"] = np.stack(
                [triggered, np.zeros_like(triggered), np.zeros_like(triggered)]
            )
            for ref, caption in enumerate(("current", "history")):
                for method, box, gate, write in (
                    ("full", 0, False, False),
                    ("cascade", 0, True, False),
                    ("focus", 1, True, False),
                    ("write", 1, True, True),
                ):
                    scores = margin[:, box, ref]
                    result = run(
                        distances, pairwise, scores, threshold, delay, gate, write
                    )
                    if gate:
                        assert not (result[1] & ~triggered).any()
                    if write:
                        limit = 75
                        short = run(
                            distances[:limit],
                            pairwise[:limit, :, :limit],
                            scores[:limit],
                            threshold,
                            delay,
                            gate,
                            write,
                        )
                        assert np.array_equal(result[:2, :limit], short[:2])
                    cache[prefix + method + "_" + caption] = result
                calibrated = margin[:, 1, ref].astype(float) - cutoffs[ref]
                for update in (True, False):
                    tag = "cal_write_" if update else "cal_focus_"
                    cache[prefix + tag + caption] = run(
                        distances, pairwise, calibrated, threshold, delay, True, update
                    )
            cache[prefix + "random_reference"] = run(
                distances, pairwise, controls[video + "1"], threshold, delay
            )
            synthetic = np.repeat(random_calls[:, None].astype(float), 49, axis=1)
            cache[prefix + "random_schedule"] = run(
                synthetic, pairwise, margin[:, 0, 1], 0.5, delay
            )
    np.savez_compressed(OUT / "predictions.npz", **cache)
    items = [
        OUT / "bank.json",
        OUT / "local.npz",
        OUT / "predictions.npz",
        *sorted((OUT / "answers").glob("*.npz")),
    ]
    assert len(items) == 15
    items.append(OUT / "controls.npz")
    items.extend(
        Path(__file__).parent / name
        for name in (
            "loop18_protocol.md",
            "loop18_features.py",
            "loop18_judge.py",
            "loop18_replay.py",
            "loop18_controls.py",
        )
    )
    hashes = {
        str(path.relative_to(OUT.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in items
    }
    (OUT / "freeze.json").write_text(json.dumps(hashes, indent=2))
    print(len(cache), "predictions frozen")


if __name__ == "__main__":
    main()
