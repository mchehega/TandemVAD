import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://hf-mirror.com/datasets/123zdm/avenue/resolve/main/avenue.tar.gz"
SHA = "3db7bf88e4dd0360abd5fdd75e3e31659643fa29a8b8d9f881bde70f355be2fa"
SIZE = 2225699602
CHUNK = 16 * 1024**2
DEST = Path("data/avenue.tar.gz")
PARTS = Path("data/avenue-parts")
ENV = {"PATH": "/bin:/usr/bin", "NO_PROXY": "*", "no_proxy": "*"}


def fetch(i):
    a, b = i * CHUNK, min(SIZE, (i + 1) * CHUNK) - 1
    part = PARTS / f"{i:04d}"
    if part.exists() and part.stat().st_size == b - a + 1:
        return part
    for attempt in range(5):
        tmp = part.with_suffix(".tmp")
        args = [
            "curl",
            "-q",
            "--noproxy",
            "*",
            "--proxy",
            "",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-fLsS",
            "--max-time",
            "240",
            "--connect-timeout",
            "15",
            "--max-filesize",
            str(b - a + 1),
            "--range",
            f"{a}-{b}",
            "-o",
            str(tmp),
            "-w",
            "%{http_code} %{speed_download}",
            URL,
        ]
        r = subprocess.run(args, env=ENV, text=True, stdout=subprocess.PIPE)
        if (
            r.returncode == 0
            and r.stdout.startswith("206 ")
            and tmp.stat().st_size == b - a + 1
        ):
            tmp.replace(part)
            print(f"part {i} OK {r.stdout}", flush=True)
            return part
        time.sleep(2**attempt)
    raise IOError(f"failed range {a}-{b}")
