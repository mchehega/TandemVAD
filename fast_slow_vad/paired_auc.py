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
