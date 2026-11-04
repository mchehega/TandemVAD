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
