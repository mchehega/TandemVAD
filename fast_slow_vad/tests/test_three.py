import csv
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

from three_eval import METHODS, OUT, by_clip, combine, head_smooth, window_means
from three_heads import fit, metrics, robust_heads


class ThreeMethods(unittest.TestCase):
    def test_maximum_per_view_then_weight(self):
        x = [
            [[1, 0, 0], [0, 0.9, 0], [0, 0, 0.8]],
            [[0.3, 0, 0], [0, 0.6, 0], [0, 0, 0.1]],
        ]
        np.testing.assert_array_equal(combine(x), [0.95, 0.37])
        np.testing.assert_array_equal(
            combine([[[0.5, 0, 0]], [[0, 1, 0]]]), [0.30, 0.30]
        )
        for bad in ([[[0.11, 0, 0]]], [[[1.1, 0, 0]]], [[[0, 0]]]):
            with self.assertRaises(ValueError):
                combine(bad)

    def test_smoothing_resets(self):
        v = np.r_[np.zeros(8), np.ones(9)]
        for fn in (head_smooth, lambda x: gaussian_filter1d(x, 15)):
            z = by_clip(v, [8, 9], fn)
            np.testing.assert_array_equal(z[:8], 0)
            self.assertEqual(len(z), len(v))
        np.testing.assert_array_equal(head_smooth([0.2]), [0.2])
        np.testing.assert_allclose(window_means(np.arange(6), [2, 4]), [0.5, 3.5])

    def test_calibration_separation(self):
        with self.assertRaises(ValueError):
            fit("ped2", "ped2", 1)
        with self.assertRaises(ValueError):
            fit("ped2", "avenue", 1, 0)
        x = np.random.default_rng(41).normal(size=(40, 5))
        y = np.arange(40) < 20
        x[y] += 4
        f, kl, mmd, nmi = metrics((x, y))
        self.assertTrue(f > 0 and kl > 0 and 0 < mmd <= np.sqrt(2) and nmi > 0.9)

    def test_prompt_stability(self):
        z = np.repeat(
            np.array(
                [[0.0, 1.0, 0.75, 0.2, 0.3, 0.4], [0.0, 0.0, 0.75, 1.0, 0.3, 0.4]]
            )[:, :, None],
            4,
            axis=2,
        )
        rss, top = robust_heads(z)
        self.assertEqual(top[0], 2)
        np.testing.assert_allclose(rss, [0, 0.25, 0.75, 0.4, 0.3, 0.4])

    @unittest.skipUnless((OUT / "summary.csv").exists(), "requires saved comparison")
    def test_saved_predictions(self):
        with (OUT / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        for ds, n, calls in [
            ("ped2", 2010, [0, 1485, 99, 22]),
            ("avenue", 15324, [0, 4545, 303, 40]),
        ]:
            group = [r for r in rows if r["dataset"] == ds]
            self.assertEqual(tuple(r["method"] for r in group), METHODS)
            self.assertEqual([int(r["queries"]) for r in group], calls)
            with np.load(OUT / ds / "scores.npz") as f:
                self.assertEqual(len(f["gt"]), n)
                for r in group:
                    self.assertAlmostEqual(
                        roc_auc_score(f["gt"], f[r["method"]]), float(r["auc"])
                    )
                    self.assertLessEqual(int(r["timely"]), int(r["detected"]))
                    self.assertAlmostEqual(
                        int(r["fp"]) / int(r["normal"]), float(r["far"])
                    )
