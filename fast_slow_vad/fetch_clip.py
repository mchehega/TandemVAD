import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("models/clip-vit-base-patch32")
BASE = "https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/"
SHA = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
N = 605247071
CHUNK = 16 * 2**20


def get(name, path, size, args=()):
    if path.exists() and path.stat().st_size == size:
        return
    for i in range(5):
        tmp = path.with_suffix(".download")
        p = subprocess.run(
            [
                "curl",
                "-q",
                "--noproxy",
                "*",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--max-time",
                "150",
                "--max-filesize",
                str(size),
                *args,
                BASE + name,
                "-o",
                str(tmp),
            ],
            env={"PATH": "/usr/bin:/bin"},
        )
        if p.returncode == 0 and tmp.stat().st_size == size:
            tmp.replace(path)
            print(path, size, flush=True)
            return
        time.sleep(2**i)
    raise RuntimeError(path)


def part(i):
    start = i * CHUNK
    stop = min(start + CHUNK, N)
    path = ROOT / f"part{i:03d}"
    get("pytorch_model.bin", path, stop - start, ["--range", f"{start}-{stop - 1}"])
    return path
