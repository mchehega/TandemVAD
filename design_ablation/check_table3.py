import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LABELS = HERE.parent / "fast_slow_vad/data/ped2"
ROWS = {
    "经 VLM 确认后报警": ("results20_symmetric", "ordered"),
    "直接报警": ("results20_symmetric", "bypass"),
    "仅当前画面": ("results18", "d0_full_current"),
    "加入正常参考画面": ("results18", "d0_full_history"),
    "加入判为正常的窗口": ("results18", "d0_write_history"),
    "保持不变": ("results18", "d0_focus_history"),
}


def main():
    truth = [np.load(LABELS / f"Test{i:03d}_gt.npy").astype(bool) for i in range(1, 13)]
    y, table = np.concatenate(truth), {}
    for name, (folder, key) in ROWS.items():
        with np.load(HERE / folder / "predictions.npz") as data:
            alarm = np.concatenate(
                [data[f"testing{i:02d}_{key}"][0] for i in range(1, 13)]
            ).astype(bool)
        table[name] = dict(
            recall=round(100 * float(alarm[y].mean()), 2),
            far=round(100 * float(alarm[~y].mean()), 2),
        )
        print(name, table[name])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(
            json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
