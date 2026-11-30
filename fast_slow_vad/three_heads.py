import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import MinMaxScaler

from pilot import labels
from three_infer import CACHE, DS, OUT, PROMPTS
from vlm_all import all_windows


def metrics(pair):
    x, y = pair
    a, b = x[y], x[~y]
    d = x.shape[1]
    delta = a.mean(0) - b.mean(0)
    eye = np.eye(d)
    scatter = (len(a) - 1) * np.cov(a.T) + (len(b) - 1) * np.cov(b.T) + 1e-6 * eye
    w = np.linalg.solve(scatter, delta)
    denom = w @ scatter @ w
    fisher = (w @ delta) ** 2 / denom if denom >= 1e-9 else 0.0
    ca, cb = [
        LedoitWolf(store_precision=False).fit(z).covariance_ + 1e-10 * eye
        for z in (a, b)
    ]
    ia, ib = np.linalg.inv(ca), np.linalg.inv(cb)
    kl = (
        np.trace(ia @ cb + ib @ ca) - 2 * d + delta @ (ia + ib) @ delta
    ) / 4  # 两方向的行列式项相消
    both = np.concatenate([a, b])
    distances = cdist(both, both, metric="sqeuclidean")
    nonzero = distances[distances > 0]
    gamma = 0.5 / np.median(nonzero) if len(nonzero) else 1.0
    kernel = np.exp(-gamma * distances)
    k = len(a)
    mmd2 = kernel[:k, :k].mean() + kernel[k:, k:].mean() - 2 * kernel[:k, k:].mean()
    clusters = KMeans(n_clusters=2, n_init="auto", random_state=42).fit_predict(both)
    nmi = normalized_mutual_info_score(
        np.arange(len(x)) >= k, clusters, average_method="geometric"
    )
    return fisher, np.clip(kl, 0, 1e6), np.sqrt(max(0, mmd2)), nmi


def robust_heads(raw):
    per_prompt = np.stack(
        [MinMaxScaler().fit_transform(values).mean(1) for values in raw]
    )
    rss = per_prompt.mean(0) - 0.5 * per_prompt.std(0)
    return rss, np.argsort(rss)[::-1][:5]


def load(ds, prompt):
    rows = list(all_windows(ds))
    blocks = []
    tokens = []
    hashes = []
    model_keys = set()
    for clip in dict.fromkeys(r["clip"] for r in rows):
        with np.load(CACHE / ds / (clip + "_heads.npz")) as f:
            meta = json.loads(str(f["meta"]))
            model_keys.add(meta["model"])
            assert meta["prompts"] == PROMPTS
            assert meta["visual"] == [r["visual"] for r in rows if r["clip"] == clip]
            blocks.append(f[prompt])
            tokens.extend(f[prompt + "_tokens"])
            hashes.append(str(f["signature"]))
    assert len(model_keys) == 1 and len(rows) == len(tokens)
    x = np.concatenate(blocks).reshape(len(rows), 36 * 32, 128).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite head")
    return x, rows, np.array(tokens), hashes, model_keys.pop()


def window_labels(source, rows):
    gt = labels(source, rows)
    return np.array(
        [gt[r["clip"]][r["start"] : r["stop"]].any() for r in rows], dtype=bool
    )


def partition(rows, parity):
    return np.array([parity is None or int(r["clip"][4:]) % 2 == parity for r in rows])
