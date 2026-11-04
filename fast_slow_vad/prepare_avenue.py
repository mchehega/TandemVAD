import hashlib
import io
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from frames import sample_indices
from mirror import DEST, SHA

ROOT = Path("data/avenue")
FPS = 25


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with DEST.open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            h.update(chunk)
    if h.hexdigest() != SHA:
        raise ValueError("archive integrity check failed")
    files = defaultdict(dict)
    with tarfile.open(DEST, mode="r|gz", bufsize=1024**2) as t:
        for m in t:
            if not m.isfile():
                continue
            if m.name == "avenue/avenue.mat":
                gt = loadmat(io.BytesIO(t.extractfile(m).read()))["gt"][0]
                continue
            r = re.fullmatch(
                r"avenue/(training|testing)/frames/(\d+)/(\d+)\.jpg", m.name
            )
            if r:
                clip = ("Train" if r[1] == "training" else "Test") + f"{int(r[2]):03d}"
                i = int(r[3])
                if i in files[clip]:
                    raise ValueError(f"duplicate {m.name}")
                needed = i < 50 or i % 25 in (0, 12)
                files[clip][i] = t.extractfile(m).read() if needed else None
    assert len(gt) == 21 and len(files) == 37, list(files)
    print("frames", [(k, len(x)) for k, x in sorted(files.items())], flush=True)
    info = dict(sha256=SHA, fps=FPS, clips={})
    mask_archive = Path("data/ground_truth_demo.zip")
    for name, parts in sorted(files.items()):
        n = len(parts)
        assert set(parts) == set(range(n)), (name, min(parts), max(parts), n)
        idx = sample_indices(n, FPS)
        frames = np.stack(
            [
                cv2.imdecode(np.frombuffer(parts[i], np.uint8), cv2.IMREAD_COLOR)[
                    :, :, ::-1
                ]
                for i in idx
            ]
        )
        np.save(ROOT / (name + ".npy"), frames, allow_pickle=False)
        y = np.zeros(n, np.uint8)
        disagreement = None
        if name.startswith("Test"):
            k = int(name[4:])
            for a, b in gt[k - 1].T:
                assert 1 <= a <= b <= n, (name, a, b, n)
                y[int(a) - 1 : int(b)] = 1
            if mask_archive.exists():
                with zipfile.ZipFile(mask_archive) as z:
                    cells = loadmat(
                        io.BytesIO(
                            z.read(
                                f"ground_truth_demo/testing_label_mask/{k}_label.mat"
                            )
                        )
                    )["volLabel"][0]
                mask = np.asarray([cell.any() for cell in cells], np.uint8)
                assert len(mask) == n, (name, len(mask), n)
                disagreement = int((mask != y).sum())
                np.save(ROOT / (name + "_mask.npy"), mask, allow_pickle=False)
                del cells
        np.save(ROOT / (name + "_gt.npy"), y, allow_pickle=False)
        info["clips"][name] = dict(
            frames=n, positive=int(y.sum()), mask_disagreement=disagreement
        )
        print(name, n, len(idx), int(y.sum()), disagreement, flush=True)
    (ROOT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
