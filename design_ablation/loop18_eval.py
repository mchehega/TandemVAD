import csv
import hashlib
import json

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score
from loop18_features import OUT, ROOT, TEST, aggregate


def rising(mask):
    return mask & ~np.r_[False, mask[:-1]]


def count(truth, alarm, query, write):
    start = np.flatnonzero(truth)[0]
    return dict(
        hit=int(alarm[truth].any()),
        tp=int(alarm[truth].sum()),
        fp=int(alarm[~truth].sum()),
        fp_runs=int(rising(alarm & ~truth).sum()),
        calls=int(query.sum()),
        writes=int(write.sum()),
        writes_on_event=int(write[truth].sum()),
        onset30=int(start > 0 and rising(alarm)[start : start + 30].any()),
        start_observable=int(start > 0),
        positive=int(truth.sum()),
        negative=int((~truth).sum()),
    )
