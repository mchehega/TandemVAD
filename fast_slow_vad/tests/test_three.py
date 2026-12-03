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
