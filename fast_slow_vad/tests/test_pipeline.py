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

    def test_trigger_boundaries(self):
        rows = [
            dict(clip=k, z=z)
            for k, z in [
                ("a", [0, 2]),
                ("a", [2, 2]),
                ("a", [2, 2]),
                ("b", [2, 0]),
                ("b", [2, 2]),
            ]
        ]
        self.assertEqual(
            select_windows(rows, 1.0, 2, 1).tolist(), [False, True, False, False, True]
        )

    def test_write_gate_is_strict_and_causal(self):
        rng = np.random.default_rng(302)
        clips = {
            k: rng.normal(size=(24, 12, 16)).astype(np.float32)
            for k in ["Train001", "Train002", "Train003", "Test001"]
        }

        def loader(dataset, key):
            x = clips[key]
            return x / np.linalg.norm(x, axis=-1, keepdims=True), np.arange(24), 24, 2

        def judge(dataset, row):
            return [0.15, 0.149, 0.5, 0.8, 0.05, 0.15][row["a"] // 4]

        with patch("fast.load_clip", side_effect=loader):
            cfg = Policy(threshold=-1e6, cooldown=0, capacity=20)
            out = run("example", clips, "test", cfg, judge, write=True)
            self.assertEqual(
                [r["written"] for r in out], [False, True, False, False, True, False]
            )
            self.assertEqual([r["size"] for r in out], [16, 16, 20, 20, 20, 20])
            clips["Test001"][12:] *= -1
            replay = run("example", clips, "test", cfg, judge, write=True)
            self.assertEqual(
                [r["scores"] for r in out[:3]], [r["scores"] for r in replay[:3]]
            )

    def test_events_and_sparse_scoring(self):
        truth = {"a": np.array([1, 0, 1, 0, 0]), "b": np.array([1, 1])}
        ev = events(truth)
        self.assertEqual(ev, [("a", 0, 1), ("a", 2, 3), ("b", 0, 2)])
        rows = [
            dict(clip="a", start=0, stop=5, visual=[0, 1, 3, 4], called=True, p=0.8),
            dict(clip="b", start=0, stop=2, visual=[0, 1], called=False, p=None),
        ]
        self.assertEqual(coverage_matrix(rows, ev)[:, 0].tolist(), [True, True, False])
        self.assertEqual(
            coverage_matrix(rows, ev, True)[:, 0].tolist(), [True, False, False]
        )
        self.assertEqual(per_frame(rows, truth, False).tolist(), [0.8] * 5 + [0.0, 0.0])

    def test_real_logs_if_present(self):
        for dataset in ("ped2", "avenue"):
            for path in (Path("results") / dataset).glob("*/metrics.json"):
                records = {r["method"]: r for r in json.loads(path.read_text())}
                for m in ["fixed", "online", "strict"]:
                    if m not in records:
                        continue
                    ref = records["uniform" if m == "fixed" else "uniform_" + m]
                    r = records[m]
                    self.assertEqual(r["calls"], ref["calls"])
                    self.assertLessEqual(r["detected"], r["covered"])
                    self.assertLessEqual(r["shown"], r["covered"])
                    self.assertLessEqual(r["contaminated_writes"], r["writes"])
                    self.assertLessEqual(r["writes"], r["calls"])
                    self.assertLessEqual(r["calls"], r["windows"])
                if path.parent.name.startswith("test"):
                    self.assertEqual(
                        records["fixed"]["events"], {"ped2": 12, "avenue": 47}[dataset]
                    )


if __name__ == "__main__":
    unittest.main()
