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

    def test_gate_does_not_use_scores_from_the_judge(self):
        def row(i):
            x = np.arange(4, dtype=float) + i
            return dict(
                clip="Test001",
                start=4 * i,
                stop=4 * i + 4,
                original=i % 3 == 0,
                r4_joint=x,
                change=x,
                r1_route=x,
            )

        cal = [row(i) for i in range(10)]
        stream = [row(i) for i in range(12)]
        masked = [dict(r, p=1, alarm=True, gt=1, vlm_id="unused") for r in stream]
        self.assertEqual(
            reserve_route(RESERVE, cal, stream, 4),
            reserve_route(RESERVE, cal, masked, 4),
        )

    def test_judge_only_called_after_routing(self):
        def fake_clip(ds, clip):
            return np.ones((24, 3, 4), np.float32) / 2, np.arange(24), 24, 2

        keys = ["Train001", "Train002", "Train003", "Test001"]
        calls = []

        def judge(ds, row):
            calls.append(row["start"])
            return 0.9

        def gate(row, block):
            self.assertEqual(len(block), row["b"] - row["a"])
            self.assertIsNone(row["p"])
            return row["start"] in (4, 8)

        with patch("fast.load_clip", side_effect=fake_clip):
            base = run("stub", keys, "test", Policy(top=1))
            rows = run("stub", keys, "test", Policy(top=1), judge, route_window=gate)
        self.assertEqual(calls, [4, 8])
        self.assertEqual([w["original"] for w in rows], [w["called"] for w in base])
        self.assertEqual(
            [w["p"] is not None for w in rows], [w["called"] for w in rows]
        )

    @unittest.skipUnless(
        Path("results/r7/summary.csv").exists(), "R7 scores unavailable"
    )
    def test_paired_counts(self):
        with Path("results/r7/summary.csv").open() as f:
            summary = [
                r
                for r in csv.DictReader(f)
                if r["split"] == "test" and r["labels"] == "gt"
            ]
        with Path("results/r7/events.csv").open() as f:
            events = list(csv.DictReader(f))
        with Path("results/r7/windows.csv").open() as f:
            windows = list(csv.DictReader(f))
        for ds, (budget, n) in BUDGET.items():
            rows = [r for r in summary if r["dataset"] == ds]
            stream = [r for r in windows if r["dataset"] == ds]
            self.assertEqual(len(stream), n)
            self.assertEqual(len({r["tokens"] for r in rows}), 1)
            self.assertEqual({r["method"] for r in rows}, {"r6", "r7", "motion"})
            for s in rows:
                m = s["method"]
                self.assertEqual(sum(int(r[m + "_called"]) for r in stream), budget)
                self.assertEqual(
                    sum(int(r[m + "_fp"]) for r in stream), int(s["false_alarm_frames"])
                )
                self.assertEqual(
                    sum(int(r[m + "_alarmed"]) for r in events if r["dataset"] == ds),
                    int(s["detected"]),
                )
            self.assertTrue(
                all(int(r["credit"]) >= 0 and r["reason"] != "deadline" for r in stream)
            )
            self.assertEqual(int(stream[-1]["credit"]), 0)
