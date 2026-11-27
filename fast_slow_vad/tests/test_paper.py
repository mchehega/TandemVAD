import csv
import json
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from joint_fast import joint_score
from paired_auc import auc_draws
from paper_scores import ROOT, StreetSceneFG, dino_distances, squared_regions, tubes
from routing import BUDGET, channels, choose, fast_decisions, top_mean


def normalized(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class TestPaperMethods(unittest.TestCase):
    def test_unrestricted_and_corresponding_cosines(self):
        bank = np.array([np.eye(2)], dtype=np.float32)
        g, local = dino_distances(bank[:, ::-1], bank)
        np.testing.assert_array_equal(g, [[0, 0]])
        np.testing.assert_array_equal(local, [[1, 1]])
        x = np.arange(384, dtype=float)[None]
        arr = dict(global_d=x, local_d=x, motion=x, street=np.ones(1))
        self.assertEqual(channels(arr)["anomalydino"][0], 382)

    def test_tube_alignment_and_overlap(self):
        rng = np.random.default_rng(101)
        refs = rng.random((10, 60, 80), dtype=np.float32)
        frames = rng.random((4, 60, 80), dtype=np.float32)
        distances = [squared_regions(frame, refs) for frame in frames]
        actual = tubes(distances, np.array([3, 9]))
        for i, start in enumerate((0, 6)):
            for y in range(2):
                for x in range(3):
                    sl = np.s_[:, y * 20 : y * 20 + 40, x * 20 : x * 20 + 40]
                    diff = frames[sl] - refs[start : start + 4][sl]
                    self.assertAlmostEqual(
                        actual[i, y, x], np.square(diff).sum(dtype=float), places=5
                    )
        np.testing.assert_array_equal(
            StreetSceneFG.overlap(np.ones((2, 2))), [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
        )

    def test_pruned_against_exhaustive(self):
        rng = np.random.default_rng(32)
        for k in (1, 8, 30, 45):
            bank = normalized(rng.normal(size=(4, 45, 7)).astype("float32"))
            x = normalized(rng.normal(size=(6, 45, 7)).astype("float32"))
            g, local = dino_distances(x, bank, batch=2)
            motion = np.maximum(0, 1 - np.einsum("tpd,tpd->tp", x[1:], x[:-1]))
            expected = top_mean(g[1:] * local[1:] * motion, k)
            values = [
                joint_score(curr, prev, bank, k)[0] for curr, prev in zip(x[1:], x[:-1])
            ]
            np.testing.assert_allclose(values, expected, atol=1e-6)
            self.assertEqual(joint_score(x[0], None, bank, k), (0.0, 0))
            self.assertLess(joint_score(x[0], x[0], bank, k)[0], 1e-6)

    def test_exact_budget_and_future_independence(self):
        rng = np.random.default_rng(928)
        vals, ref = rng.normal(size=37), rng.normal(size=18)
        clips = ["A"] * 14 + ["B"] * 23
        for budget in range(len(vals) + 1):
            calls = choose(vals, clips, ref, budget)
            self.assertEqual(calls.sum(), budget)
            altered = vals.copy()
            altered[18:] += 200
            np.testing.assert_array_equal(
                choose(altered, clips, ref, budget)[:18], calls[:18]
            )
        with self.assertRaises(ValueError):
            choose(vals, clips, ref, 38)

    def test_unreviewed_majority_is_strict(self):
        cal = [{"x": np.ones(100)}]
        rows = [{"x": np.array(v)} for v in ([2, 2, 1, 1], [2, 1, 2, 1, 2])]
        t, fire = fast_decisions(cal, rows, "x")
        self.assertEqual(t, 1)
        np.testing.assert_array_equal(fire, [False, True])

    def test_cluster_resampling_with_ties(self):
        y = {"a": np.array([1, 1, 0]), "b": np.array([0, 1])}
        a, b = np.array([0.3, 0.5, 0.5]), np.array([0.6, 0.6])
        actual = auc_draws(np.r_[a, b], y, np.array([[1, 1], [2, 1]]))
        for i in range(2):
            truth = np.concatenate([y["a"]] * (i + 1) + [y["b"]])
            scores = np.concatenate([a] * (i + 1) + [b])
            self.assertAlmostEqual(actual[i], roc_auc_score(truth, scores))

    def test_results_and_cache_only_pruned_replay(self):
        if not (ROOT / "summary.csv").exists():
            self.skipTest("paper results not present")
        with (ROOT / "summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        with (ROOT / "windows.csv").open() as f:
            windows = list(csv.DictReader(f))
        for ds, (budget, n) in BUDGET.items():

            def test(row):
                return (
                    row["dataset"] == ds
                    and row["split"] == "test"
                    and row["labels"] == "gt"
                )

            rows = [r for r in summary if test(r)]
            self.assertEqual(len(rows), 9)
            self.assertEqual({int(r["calls"]) for r in rows}, {budget})
            self.assertEqual(len({r["tokens"] for r in rows}), 1)
            self.assertTrue(all(int(r["writes"]) == 0 for r in rows))
            dense = [w for w in windows if test(w) and w["method"] == "r6_decoupled"]
            old = json.loads(
                (Path("results/context") / ds / "test_cap/history.json").read_text()
            )
            pruned = json.loads((ROOT / ds / "pruned.json").read_text())
            self.assertEqual(len(dense), n)
            fused = []
            for r, w, t in zip(pruned["rows"], dense, old, strict=True):
                self.assertEqual((r["clip"], r["start"]), (w["clip"], int(w["start"])))
                self.assertEqual(r["called"], bool(int(w["called"])))
                self.assertEqual(r["alarm"], bool(int(w["alarm"])))
                self.assertEqual(r["fallback_alarm"], bool(int(w["fallback_alarm"])))
                self.assertEqual(r.get("vlm_id"), t.get("vlm_id"))
                self.assertEqual(r["p"], t["p"])
                fused.extend(np.repeat(r["fused"], np.diff(r["indices"] + [r["stop"]])))
            with np.load(ROOT / ds / "frame_scores.npz") as z:
                np.testing.assert_allclose(z["r6_decoupled_fused"], fused, atol=1e-6)
                for r in rows:
                    if r["method"] != "uniform":
                        self.assertAlmostEqual(
                            roc_auc_score(z["gt"], z[r["method"] + "_fused"]),
                            float(r["fused_auc"]),
                        )
