import hashlib
import json
import zipfile

import cv2
import numpy as np
from scipy.io import loadmat

from loop17_extract import ROOT
from loop18_features import TEST
from loop19_policy import OUT as LIVE
from loop20_motion import OUT, LAGS


def verify():
    for name, digest in json.loads((OUT / "freeze.json").read_text()).items():
        path = (OUT.parent if name.startswith("loop20_") else OUT) / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def localize(data, truth, active, local, decisions):
    coverage = []
    with zipfile.ZipFile("/root/loop19/ped2slice12.zip") as archive:
        for index, row in enumerate(data):
            buf = archive.read(f"frame{index + 1:03d}.bmp")
            mask = cv2.imdecode(np.frombuffer(buf, np.uint8), 0) > 0
            assert bool(mask.any()) == bool(truth[index])
            horizontal, vertical = np.rint(row[4:6]).astype(int)
            inside = mask[
                max(0, vertical - 8) : vertical + 24,
                max(0, horizontal - 8) : horizontal + 8,
            ]
            coverage.append(float(inside.sum() / max(1, mask.sum())))
    coverage = np.array(coverage)
    return dict(
        peak=float(data[truth, 0].max()),
        peak_frame=int(np.argmax(np.where(truth, data[:, 0], -1)) + 1),
        half_covered=int((coverage >= 0.5).sum()),
        overlap=int((coverage > 0).sum()),
        half_covered_active=int(((coverage >= 0.5) & active).sum()),
        half_covered_queried=int(((coverage >= 0.5) & local).sum()),
        half_covered_yes=int(((coverage >= 0.5) & local & decisions).sum()),
        requests=[
            dict(
                frame=int(index + 1),
                coverage=round(float(coverage[index]), 4),
                yes=bool(decisions[index]),
                event=bool(truth[index]),
            )
            for index in np.flatnonzero(local)
        ],
    )
