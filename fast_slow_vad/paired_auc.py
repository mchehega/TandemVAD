import numpy as np


def auc_draws(scores, truth, counts):
    split = np.split(scores, np.cumsum([len(y) for y in truth.values()])[:-1])
    pos = [s[y.astype(bool)] for s, y in zip(split, truth.values(), strict=True)]
    neg = [
        np.sort(s[~y.astype(bool)]) for s, y in zip(split, truth.values(), strict=True)
    ]
    wins = np.array(
        [
            [
                (
                    np.searchsorted(n, p, "left").sum()
                    + np.searchsorted(n, p, "right").sum()
                )
                * 0.5
                for n in neg
            ]
            for p in pos
        ]
    )
    denom = (counts @ np.array(list(map(len, pos)))) * (
        counts @ np.array(list(map(len, neg)))
    )
    valid = denom > 0
    return np.einsum("ij,ij->i", counts @ wins, counts)[valid] / denom[valid]


def paired(ds, truth, arrays, metrics):
    n = len(truth)
    draws = np.random.default_rng(20261222).multinomial(n, np.full(n, 1 / n), size=2000)
    counts = np.vstack([np.ones(n, int), draws])
    out = []
    for metric in ("front", "fused"):
        auc = {m: auc_draws(x[metric], truth, counts) for m, x in arrays.items()}
        for name, stats in auc.items():
            np.testing.assert_allclose(
                stats[0], metrics[name][metric + "_auc"], atol=1e-12
            )
        for ours in ("r4_joint", "r6_decoupled"):
            for ref in ("street_fg", "anomalydino", "previous"):
                delta = auc[ours] - auc[ref]
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                out.append(
                    dict(
                        dataset=ds,
                        metric=metric,
                        method=ours,
                        reference=ref,
                        delta_auc=delta[0],
                        lo=lo,
                        hi=hi,
                        valid=len(delta) - 1,
                    )
                )
    return out
