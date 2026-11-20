import json
import unittest
from pathlib import Path

import numpy as np

from fast import uniform
from pilot import coverage_matrix, events, labels
from vlm_all import OUT, VARIANTS
from vlm_all_metrics import check_match, subset, uniform_offsets


class AllWindows(unittest.TestCase):
    def test_selector_does_not_change_full_trace(self):
        rows = [
            dict(called=True, p=p, written=False, vlm_id=str(i))
            for i, p in enumerate((0.9, 0.5, 0.3))
        ]
        restricted = subset(rows, {1, 2})
        self.assertNotIn("vlm_id", restricted[0])
        self.assertIsNone(restricted[0]["p"])
        self.assertFalse(restricted[0]["called"])
        self.assertEqual(rows[0]["p"], 0.9)
        self.assertEqual(rows[1:], restricted[1:])
        with self.assertRaises(ValueError):
            subset(restricted, {1})
