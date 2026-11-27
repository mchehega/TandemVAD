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
