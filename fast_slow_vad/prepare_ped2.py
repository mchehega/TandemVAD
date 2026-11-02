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
