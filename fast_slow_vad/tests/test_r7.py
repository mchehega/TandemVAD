import csv
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import Policy, run
from r7_route import RESERVE, Reserve, reserve_route
from routing import BUDGET


class TestR7(unittest.TestCase):
    def test_transfer_and_cooldown(self):
        gate = Reserve(RESERVE, 7, 3)
        tokens = [
            ("A", False, 2.0, 2.0, 2.0),
            ("A", True, 0.2, 0.2, 0.4),
            ("A", True, 0.2, 0.2, 0.4),
            ("A", False, 0.8, 2.0, 0.4),
            ("A", False, 0.8, 2.0, 0.4),
            ("B", False, 0.8, 2.0, 0.4),
            ("B", True, 0.2, 0.2, 1.0),
        ]
        out = [gate.step(*t) for t in tokens]
        self.assertEqual(
            [r[1] for r in out],
            ["skip", "defer", "defer", "motion", "skip", "motion", "retain"],
        )
        self.assertEqual([r[2] for r in out], [0, 1, 2, 1, 1, 0, 0])
        with self.assertRaises(ValueError):
            gate.step(*tokens[0])

    def test_budget_and_future_independence(self):
        rng = np.random.default_rng(931)
        n = 23
        seq = [
            ("a" if i < 9 else "b", bool(i % 5 == 0), *rng.normal(size=3))
            for i in range(n)
        ]

        def apply(x, k):
            g = Reserve(RESERVE, n, k)
            return [g.step(*v) for v in x]

        for k in range(n + 1):
            out = apply(seq, k)
            self.assertEqual(sum(int(x[0]) for x in out), k)
            changed = seq[:12] + [("c", True, 1.0, 7.0, 1.0)] * (n - 12)
            self.assertEqual(out[:12], apply(changed, k)[:12])
        with self.assertRaises(ValueError):
            Reserve(RESERVE, 2, 3)
        with self.assertRaises(ValueError):
            Reserve(RESERVE, 1, 0).step("a", False, np.nan, 1.0, 1.0)
