import json
from pathlib import Path

import cv2
import numpy as np

from fast import load_clip

ROOT = Path("results/paper")
SEED = ("Train001", "Train002")
CAL = tuple(f"Train{i:03}" for i in range(3, 11))
CONTROL = tuple(f"Train{i:03}" for i in range(11, 17))


def dino_distances(x, refs, batch=4):
    all_d, local_d = [], []
    bank = refs.reshape(-1, refs.shape[-1])
    for i in range(0, len(x), batch):
        q = x[i : i + batch]
        sim = (q.reshape(-1, q.shape[-1]) @ bank.T).reshape(
            len(q), q.shape[1], *refs.shape[:2]
        )
        all_d.append(1 - sim.max(axis=(2, 3)))
        local_d.append(1 - sim.diagonal(axis1=1, axis2=3).max(axis=1))
        del sim
    return tuple(np.maximum(0, np.concatenate(v)) for v in (all_d, local_d))


def rgb(ds, clip, count=None):
    with np.load(Path("cache") / ds / (clip + ".npz")) as z:
        return np.stack(
            [
                cv2.resize(f, (340, 220), interpolation=cv2.INTER_AREA)
                for f in z["rgb"][:count]
            ]
        ).astype(np.float32)


def masks(images, background, mass):
    bg = background.copy()
    for image in images:
        fg = np.abs(image - bg).mean(-1) >= 25
        yield cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 2)
        mass += 1
        bg += (image - bg) / mass


def squared_regions(frame, bank):
    summed = np.stack(  # 用积分图计算区域误差
        [
            cv2.integral(cv2.absdiff(frame, other) ** 2, sdepth=cv2.CV_64F)[::20, ::20]
            for other in bank
        ]
    )
    return (
        summed[:, 2:, 2:]
        - summed[:, :-2, 2:]
        - summed[:, 2:, :-2]
        + summed[:, :-2, :-2]
    )


def tubes(distances, ends):
    return sum(distances[-1 - i][ends - i] for i in range(4))


class StreetSceneFG:
    def __init__(self, clips):
        self.mass = sum(map(len, clips))
        self.bg = np.concatenate(clips).mean(axis=0)
        self.bank = []
        ends = []
        for frames in clips:
            base = len(self.bank)
            self.bank.extend(masks(frames, self.bg, self.mass))
            ends.extend(range(base + 3, len(self.bank)))
        self.ends = np.array(ends)
        distances = [squared_regions(f, self.bank) for f in self.bank]
        accepted = []  # 各区域独立筛选样本
        for end in self.ends:
            d2 = tubes(distances[: end + 1], self.ends)
            keep = np.ones(d2.shape[1:], bool)
            if accepted:
                keep = ~np.any(
                    (d2[: len(accepted)] < 4**2) & np.stack(accepted), axis=0
                )
            accepted.append(keep)
        self.active = np.stack(accepted)
        self.counts = self.overlap(np.ones_like(self.active[0], dtype=float))

    @staticmethod
    def overlap(regions):
        return sum(
            np.pad(regions, ((y, 1 - y), (x, 1 - x)))
            for y in range(2)
            for x in range(2)
        )

    def predict(self, frames):
        history, scores = [], []
        for mask in masks(frames, self.bg, self.mass):
            d = squared_regions(mask, self.bank)
            history = history[-3:] + [d] if history else [d] * 4  # 片头缺帧时用首帧补齐
            d2 = tubes(history, self.ends)
            nearest = np.sqrt(
                np.maximum(0, np.where(self.active, d2, np.inf).min(axis=0))
            )
            scores.append((self.overlap(nearest) / self.counts).max())
        return np.array(scores)


def build(ds):
    root = Path("cache") / ds
    info = json.loads((root / "features.json").read_text())
    refs = np.concatenate([load_clip(ds, k)[0][:24] for k in SEED])
    assert refs.shape == (48, 384, 384)
    fg = StreetSceneFG([rgb(ds, k, 24) for k in SEED])
    print(ds, "FG exemplars per region", fg.active.sum(axis=0).mean(), flush=True)
    dest = ROOT / ds
    dest.mkdir(exist_ok=True, parents=True)
    for k in (
        CAL + CONTROL + tuple(sorted(k for k in info["clips"] if k.startswith("Test")))
    ):
        x, index, length, fps = load_clip(ds, k)
        with np.load(root / (k + ".npz")) as z:
            assert str(z["key"]) == info["clips"][k]["key"]
        global_d, local_d = dino_distances(x, refs)
        motion = np.zeros_like(local_d)
        motion[1:] = np.maximum(0, 1 - np.einsum("tpd,tpd->tp", x[1:], x[:-1]))
        street = fg.predict(rgb(ds, k))
        np.savez_compressed(
            dest / (k + ".npz"),
            global_d=global_d,
            local_d=local_d,
            motion=motion,
            street=street,
            index=index,
            length=length,
            fps=fps,
        )
        print(ds, k, len(x), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for dataset in ("ped2", "avenue"):
        build(dataset)
