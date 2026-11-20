import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from context_infer import ContextJudge, proposal, sheet
from context_metrics import compare
from fast import Bank, Policy, run


class HistoryRegion(unittest.TestCase):
    def test_box_edges_and_local_change(self):
        for yy, xx in [(0, 0), (15, 0), (0, 23), (15, 23), (8, 12)]:
            maps = np.zeros((4, 384), dtype=np.float32)
            maps[:, 24 * yy + xx] = np.arange(1, 5) / 4
            box, change = proposal(maps, 1, 640, 360)
            x0, y0, x1, y1 = box
            self.assertTrue(0 <= x0 < (xx + 0.5) * 640 / 24 < x1 <= 640)
            self.assertTrue(0 <= y0 < (yy + 0.5) * 360 / 16 < y1 <= 360)
            self.assertEqual(change, [0.25, 0.5, 0.75, 1.0])
            self.assertEqual(y1 - y0, 180)
        with self.assertRaises(ValueError):
            proposal(maps[:3], 10, 640, 360)

    def test_original_and_annotated_sheets(self):
        frames = np.array([np.full((48, 64, 3), k, np.uint8) for k in range(4)])
        original = frames.copy()
        plain = np.asarray(sheet(frames))
        marked = np.asarray(sheet(frames, [10, 10, 30, 30]))
        self.assertEqual(plain.shape, (96, 128, 3))
        for k in range(4):
            sy, sx = 48 * (k // 2), 64 * (k % 2)
            self.assertTrue((plain[sy : sy + 48, sx : sx + 64] == k).all())
            self.assertEqual(marked[sy + 10, sx + 10].tolist(), [255, 192, 0])
            self.assertEqual(marked[sy + 20, sx + 20].tolist(), [k] * 3)
        np.testing.assert_array_equal(frames, original)

    def test_distinct_clean_history_and_same_current_times(self):
        rgb = np.zeros((16, 48, 72, 3), np.uint8)

        def load(ds, key):
            return (rgb + 10 if key == "Train001" else rgb + 100), np.arange(16) * 5

        model = SimpleNamespace(precision="bf16", model_key="test")
        with patch("context_infer.read_images", side_effect=load):
            judge = ContextJudge(model, "both", 10)
            row = dict(clip="Test001", a=0, b=4, visual=[0, 5, 10, 15])
            meta, imgs = judge.prepare("ped2", row, np.ones((4, 384), np.float32))
            self.assertEqual(list(imgs), ["history", "current", "detail"])
            self.assertEqual(
                meta["reference"], dict(clip="Train001", visual=[0, 25, 50, 75])
            )
            self.assertTrue((np.asarray(imgs["history"]) == 10).all())
            self.assertTrue((np.asarray(imgs["detail"]) == 100).all())
            self.assertNotIn("Test001", json.dumps(meta["content"]))
            with self.assertRaises(ValueError):
                judge.prepare(
                    "ped2", dict(row, visual=[0, 5, 10, 20]), np.ones((4, 384))
                )

    def test_maps_observe_only_previous_writes(self):
        rng = np.random.default_rng(17)
        cfg = Policy(cooldown=0, threshold=-1e6, motion=0.2)
        keys = ["Train001", "Train002", "Train003", "Test001"]
        x = {k: rng.normal(size=(24, 12, 4)).astype("float32") for k in keys}
        for a in x.values():
            a /= np.linalg.norm(a, axis=2, keepdims=True)

        def load(ds, key):
            return x[key], np.arange(24), 24, 2

        bank = Bank(x["Train001"][:16], cfg.capacity)

        def check(ds, row, maps):
            f = x[row["clip"]]
            expected = np.stack(
                [
                    bank.patch_scores(f[t], f[t - 1] if t else None, cfg)
                    for t in row["visual"]
                ]
            )
            np.testing.assert_array_equal(maps, expected)
            self.assertEqual(bank.size, row["size"])
            if row["a"] == 0:
                bank.push(f[:4])
                return 0.1
            return 0.9

        with patch("fast.load_clip", side_effect=load):
            rows = run("ped2", keys, "test", cfg, check, write=True, include_maps=True)
        self.assertEqual(sum(r["written"] for r in rows), 1)

    def test_paired_scores_if_available(self):
        for ds in ["ped2", "avenue"]:
            if not (Path("results/context") / ds / "test_cap/plain.json").exists():
                continue
            summary, events, windows, _, checks = compare(ds, "test_cap")
            lookup = {r["method"]: r for r in summary}
            self.assertEqual(
                checks["frozen_matched_calls"], sum(r["called"] for r in windows)
            )
            self.assertEqual(
                sum(e["change"] for e in events),
                lookup["both"]["detected"] - lookup["fixed"]["detected"],
            )
            self.assertEqual(lookup["both"]["calls"], lookup["fixed"]["calls"])
            self.assertEqual(lookup["both"]["covered"], lookup["fixed"]["covered"])
            self.assertGreater(
                lookup["both"]["input_tokens"], lookup["fixed"]["input_tokens"]
            )
