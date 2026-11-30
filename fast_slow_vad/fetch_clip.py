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


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, size in [
        ("config.json", 4186),
        ("merges.txt", 524657),
        ("preprocessor_config.json", 316),
        ("vocab.json", 862328),
        ("tokenizer_config.json", 592),
        ("special_tokens_map.json", 389),
    ]:
        get(name, ROOT / name, size)
    target = ROOT / "pytorch_model.bin"
    if not target.exists() or target.stat().st_size != N:
        with ThreadPoolExecutor(6) as workers, (ROOT / "assembled.tmp").open("wb") as f:
            for p in workers.map(part, range((N + CHUNK - 1) // CHUNK)):
                f.write(p.read_bytes())
        if hashlib.sha256((ROOT / "assembled.tmp").read_bytes()).hexdigest() != SHA:
            raise RuntimeError("checksum mismatch")
        (ROOT / "assembled.tmp").replace(target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("checksum mismatch")
    with target.open("rb") as checkpoint:
        for i in range((N + CHUNK - 1) // CHUNK):
            block = checkpoint.read(CHUNK)
            tmp = ROOT / f"part{i:03d}"
            if tmp.is_file() and not tmp.is_symlink() and tmp.read_bytes() == block:
                tmp.unlink()
    print(target, SHA, flush=True)
