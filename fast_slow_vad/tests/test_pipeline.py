import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import (
    Bank,
    Policy,
    Running,
    chunks,
    run,
    schedule,
    select_windows,
    selected,
    uniform,
)
from frames import sample_indices
from metrics import per_frame
from pilot import coverage_matrix, events


class Components(unittest.TestCase):
    def test_window_partition_and_equal_budget(self):
        for n in range(4, 100):
            edges = chunks(n)
            self.assertEqual([i for a, b in edges for i in range(a, b)], list(range(n)))
            for a, b in edges:
                self.assertEqual(len(set(selected(a, b))), 4)
                self.assertLessEqual(b - a, 7)
            for budget in range(n + 1):
                subset = uniform(n, budget)
                self.assertEqual(len(subset), budget)
                self.assertTrue(subset <= set(range(n)))
        self.assertEqual(sample_indices(36, 25).tolist(), [0, 11, 23, 35])

    def test_normal_bootstrap_and_split(self):
        keys = [f"Train{i:03d}" for i in range(1, 17)] + [
            f"Test{i:03d}" for i in range(1, 22)
        ]
        init, stream = schedule(keys, "long")
        self.assertEqual(init, keys[:2])
        self.assertEqual(sorted(stream), sorted(keys[2:]))
        self.assertEqual([k for k in stream if k.startswith("Test")], keys[16:])

    def test_welford_uses_history(self):
        s = Running()
        for x in [1.0, 2.0, 3.0, 4.0]:
            s.step(x)
        self.assertAlmostEqual(s.step(50.0), (50 - 2.5) / np.std([1, 2, 3, 4], ddof=1))
        self.assertAlmostEqual(s.mu, 12.0)

    def test_fifo_topk_and_motion(self):
        a = np.array([[1.0, 0.0], [1.0, 0.0]], np.float32)
        b = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
        cfg = Policy(top=1, motion=0.2)
        bank = Bank([a], 2)
        self.assertAlmostEqual(bank.score(b, None, cfg), 1.0)
        self.assertAlmostEqual(bank.score(b, a, cfg), 1.2, places=5)
        bank.push([b])
        self.assertAlmostEqual(bank.score(b, None, cfg), 0.0)
        bank.push([-a])
        self.assertEqual(bank.size, 2)
        self.assertAlmostEqual(bank.score(a, None, cfg), 1.0)
