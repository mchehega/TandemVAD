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
