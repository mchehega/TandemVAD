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

    def test_all_offsets_full_cycle_and_threshold(self):
        y = {"Test001": np.array([0, 1, 0, 1], dtype=int)}
        rows = [
            dict(clip="Test001", start=i, stop=i + 1, p=p)
            for i, p in enumerate((0.6, 0.5, 0.1, 0.499))
        ]
        values = uniform_offsets("test", "plain", rows, y, {0})
        self.assertEqual([v["detected"] for v in values], [0, 1, 0, 0])
        self.assertEqual([v["false_alarm_frames"] for v in values], [1, 0, 0, 0])

    def test_saved_probabilities_match_original_and_aggregate(self):
        for ds in ("ped2", "avenue"):
            root = Path("results") / ds / "test_cap"
            for name in VARIANTS:
                path = OUT / ds / (name + ".json")
                if not path.exists():
                    continue
                rows = json.loads(path.read_text())
                self.assertEqual(len(rows), {"ped2": 99, "avenue": 303}[ds])
                self.assertTrue(
                    all(
                        r["called"] and "scores" not in r and "z" not in r for r in rows
                    )
                )
                old_path = (
                    root / "fixed.json"
                    if name == "plain"
                    else Path("results/context") / ds / "test_cap/history.json"
                )
                if not old_path.exists():
                    self.skipTest("早期对照结果未随包提供")
                old = json.loads(old_path.read_text())
                ids = {i for i, r in enumerate(old) if r["called"]}
                check_match(subset(rows, ids), old)
                if name == "plain":
                    check_match(
                        subset(rows, uniform(len(rows), len(ids))),
                        json.loads((root / "uniform.json").read_text()),
                    )
                if not (OUT / "summary.json").exists():
                    continue
                stats = json.loads((OUT / "summary.json").read_text())
                y = labels(ds, rows)
                gt = np.concatenate(list(y.values()))
                for s in stats:
                    if s["dataset"] != ds or s["input"] != name:
                        continue
                    keep = {
                        "dino": ids,
                        "all": set(range(len(rows))),
                        "uniform": uniform(len(rows), len(ids)),
                    }[s["selection"]]
                    active = np.array(
                        [i in keep and r["p"] >= 0.5 for i, r in enumerate(rows)]
                    )
                    alarm = np.repeat(active, [r["stop"] - r["start"] for r in rows])
                    self.assertEqual(len(gt), len(alarm))
                    self.assertEqual(
                        int((alarm & (gt == 0)).sum()), s["false_alarm_frames"]
                    )
                    self.assertEqual(
                        int(coverage_matrix(rows, events(y))[:, active].any(1).sum()),
                        s["detected"],
                    )
