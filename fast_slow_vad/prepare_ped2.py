import argparse
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/ped2")
TRAIN = [120, 150, 150, 180, 180, 150, 150, 120, 180, 180, 180, 180, 180, 150, 150, 150]
TEST = [180, 180, 150, 180, 150, 180, 180, 180, 120, 150, 180, 180]


def local_records(source):
    with source.open("rb") as f:
        while (h := f.read(30)).startswith(b"PK\x03\x04"):
            flags, codec, _, _, crc, size, raw, namesize, extra = struct.unpack(
                "<HHHHIIIHH", h[6:]
            )
            name = f.read(namesize).decode()
            if "/dataset1/" in name:
                break
            f.seek(extra, 1)
            if flags & 9 or codec not in (0, 8) or max(size, raw) > 2**20:
                raise ValueError(name)
            body = f.read(size)
            if codec == 8:
                body = zlib.decompress(body, -15)
            if len(body) != raw or zlib.crc32(body) != crc:
                raise ValueError("CRC or size mismatch for " + name)
            yield name, body


def prepare(source):
    records = {}
    digest = hashlib.sha256()
    for name, raw in local_records(source):
        name = name.replace("_gt/frame", "_gt/")
        m = re.fullmatch(
            r"[^/]+/UCSDped2/((?:Train|Test)/(?:\w+/\d{3}\.(?:bmp|tif)|UCSDped2\.m))",
            name,
        )
        if not m:
            continue
        path = m[1]
        if path in records:
            raise ValueError("duplicate " + path)
        records[path] = raw
        digest.update(path.encode() + b"\0" + raw)
    annotations = records["Test/UCSDped2.m"].decode("ascii")
    intervals = re.findall(r"gt_frame\s*=\s*\[([^\]]*)\]", annotations)
    if len(intervals) != len(TEST):
        raise ValueError(annotations)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "UCSDped2.m").write_text(annotations)
    info = {"records_sha256": digest.hexdigest(), "files": len(records), "clips": {}}
    for split, lengths in [("Train", TRAIN), ("Test", TEST)]:
        for seq, n in enumerate(lengths, 1):
            key = f"{split}{seq:03d}"
            y = np.zeros(n, dtype=np.uint8)
            if split == "Test":
                for a, b in re.findall(r"(\d+):(\d+)", intervals[seq - 1]):
                    assert 1 <= int(a) <= int(b) <= n
                    y[int(a) - 1 : int(b)] = 1
            frames, mask = [], []
            for j in range(1, n + 1):

                def read(path):
                    v = cv2.imdecode(
                        np.frombuffer(records[path], dtype=np.uint8),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    if v is None or v.shape != (240, 360):
                        raise ValueError(path)
                    return v

                frames.append(read(f"{split}/{key}/{j:03d}.tif"))
                if split == "Test":
                    mask.append(int(read(f"{split}/{key}_gt/{j:03d}.bmp").any()))
            np.save(ROOT / f"{key}.npy", np.asarray(frames), allow_pickle=False)
            np.save(ROOT / f"{key}_gt.npy", y, allow_pickle=False)
            info["clips"][key] = dict(
                frames=n,
                positive=int(y.sum()),
                mask_disagreement=int(np.sum(y != mask)) if mask else None,
            )
    if len(records) != sum(TRAIN) + 2 * sum(TEST) + 1:
        raise ValueError("unexpected number of Ped2 files")
    (ROOT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "archive", type=Path, nargs="?", default=Path("data/UCSDped2.zip")
    )
    prepare(parser.parse_args().archive)
