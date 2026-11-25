import json
from pathlib import Path

import numpy as np

from context_infer import ContextJudge
from fast import Policy, load_clip, run
from paper_scores import CAL, CONTROL, ROOT, SEED
from slow import Judge


def joint_score(frame, prev, refs, top=30):
    if not 1 <= top <= len(frame):
        raise ValueError("invalid top count")
    if prev is None:
        return 0.0, 0
    sim = np.einsum("kpd,pd->kp", refs, frame)
    location = np.maximum(0.0, 1 - sim.max(axis=0))
    motion = np.maximum(0.0, 1 - np.einsum("pd,pd->p", prev, frame))
    weight = location * motion
    upper = location * weight  # 同位置距离是全局距离的上界
    bank = refs.reshape(-1, frame.shape[-1])

    def exact(ids):
        distances = np.maximum(0.0, 1 - (frame[ids] @ bank.T).max(axis=1))
        return weight[ids] * distances

    first = np.argpartition(upper, -top)[-top:]
    best = exact(first)
    extra = (upper + 1e-5 * weight >= best.min()) & (weight > 0)  # 给浮点误差留出余量
    extra[first] = False
    if extra.any():
        best = np.concatenate((best, exact(np.flatnonzero(extra))))
    return float(np.partition(best, -top)[-top:].mean()), len(best)


def replay(ds):
    keys = json.loads((Path("cache") / ds / "features.json").read_text())["clips"]
    refs = np.concatenate([load_clip(ds, k)[0][:24] for k in SEED])
    estimates, checked = {}, []
    for k in CAL + CONTROL + tuple(sorted(k for k in keys if k.startswith("Test"))):
        x, idx, _, _ = load_clip(ds, k)
        with np.load(ROOT / ds / f"{k}.npz") as z:
            assert np.array_equal(idx, z["index"])
            all_scores = z["global_d"] * z["local_d"] * z["motion"]
        dense = np.partition(all_scores, -30, axis=1)[:, -30:].mean(axis=1)
        pair = [
            joint_score(frame, x[j - 1] if j else None, refs)
            for j, frame in enumerate(x)
        ]
        values, queries = np.array(pair).T
        np.testing.assert_allclose(values, dense, atol=1e-6, rtol=1e-5)
        estimates[k] = values
        checked.append(
            dict(
                clip=k,
                samples=len(x),
                full=len(x) * x.shape[1],
                searched=int(queries.sum()),
                max_abs_error=float(np.max(np.abs(values - dense))),
            )
        )
    normal = np.concatenate([estimates[c] for c in CAL])
    scale = float(normal.std())
    threshold = np.quantile(normal, 0.99, method="higher")
    model = Judge(cache_only=True)
    judge = ContextJudge(model, "history", top=None)
    path = Path("results") / ds / "test_cap/fast.json"
    baseline = json.loads(path.read_text())
    rows = run(
        ds, keys, "test", Policy(**baseline["policy"]), lambda d, r: judge(d, r, None)
    )
    for row, old in zip(rows, baseline["rows"], strict=True):
        if any(
            row[k] != old[k]
            for k in ("clip", "start", "stop", "called", "scores", "visual")
        ):
            raise ValueError("gate replay mismatch")
        joint = estimates[row["clip"]][row["a"] : row["b"]]
        vote = (2 * row["p"] - 1) * scale if row["called"] else 0.0
        row["joint"] = joint.tolist()
        row["fused"] = (joint + vote).tolist()
        row["alarm"] = (row["p"] or 0) >= 0.5
        row["fallback_alarm"] = (
            row["alarm"] if row["called"] else bool((joint > threshold).mean() > 0.5)
        )
        row.pop("ms")
    assert model.fresh == 0 and model.hits == sum(r["called"] for r in rows)
    output = dict(checks=checked, threshold=float(threshold), scale=scale, rows=rows)
    (ROOT / ds / "pruned.json").write_text(
        json.dumps(output, indent=1, allow_nan=False) + "\n"
    )
    print(
        ds,
        "checked",
        sum(r["samples"] for r in checked),
        "samples, queries",
        sum(r["searched"] for r in checked),
        "/",
        sum(r["full"] for r in checked),
        "max error",
        max(r["max_abs_error"] for r in checked),
        "verified",
        model.hits,
        flush=True,
    )


if __name__ == "__main__":
    for dataset in ("ped2", "avenue"):
        replay(dataset)
