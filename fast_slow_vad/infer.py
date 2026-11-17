import argparse
import json
from pathlib import Path

from fast import Policy, rescore, run, uniform
from slow import Judge


def save(directory, name, rows):
    dest = directory / (name + ".json")
    dest.with_suffix(".tmp").write_text(json.dumps(rows, indent=1) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    print(
        directory,
        name,
        "calls",
        sum(r["called"] for r in rows),
        "writes",
        sum(r["written"] for r in rows),
        flush=True,
    )
