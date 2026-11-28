"""Regression checks against the frozen training artifact and reserved seed manifests."""
import json
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from . import train
from .export import HERE
from .head import FEATURES, VIEWS, features, predict, source_pixels


class StudentTests(unittest.TestCase):
    def test_only_permitted_records(self):
        rows = train.records()
        self.assertEqual(len(rows), 16)
        heldout = HERE.parents[1] / "evaluation/gemini_phase_planner/evidence/distill_train_manifest.json"
        excluded = set(json.loads(heldout.read_text())["heldout_parent_ids_excluded"])
        self.assertFalse(excluded & {r["parent_id"] for r in rows})
        with patch.object(train, "RECORD_SHA", "unrecognised"):
            with self.assertRaises(ValueError):
                train.records()

    def test_reserved_parents(self):
        panel = json.loads((HERE / "panel.json").read_text())
        seeds = {s for s, _ in panel["parents"]}
        root = HERE.parents[1]
        banks = json.loads((root / "configs/evaluation.json").read_text())
        act = json.loads(subprocess.check_output(["git", "-C", root, "show",
                          "b053687:evaluation/challengers/act_bolt/panel.json"]))
        sealed = json.loads((root / "evaluation/evidence/run88-handoff/sealed-kit-protocol.json").read_text())
        prior = json.loads(subprocess.check_output(["git", "-C", root, "show",
                           "6fc8429:training/grasp_outcome/protocol.json"]))
        teacher = json.loads((root / "evaluation/gemini_phase_planner/protocol.json").read_text())
        excluded = {r["seed"] for r in [*act["cases"], *sealed["cases"]]}
        for key in ("promotion", "final_untouched"):
            excluded.update(banks[key]["seeds"])
        for parents in prior["parents"].values():
            excluded.update(parents)
        for key in ("distill_train", "heldout_eval"):
            excluded.update(map(int, teacher[key]["parents"]))
        self.assertEqual(len(seeds), 6)
        self.assertFalse(seeds & excluded)

    def test_pixels_change_the_frozen_decision(self):
        # The same measured aperture and palm position with a visible/obscured
        # side view produce different actions. A fresh higher view can then verify.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.json"
            train.write_frozen_fit(path)
            model = json.loads(path.read_text())
        goal = np.zeros((360, 640, 3), np.uint8)
        goal[:, :64] = 180
        start = goal.copy()
        start[240:255, 300:320] = 160
        ref = {v: source_pixels(start, goal) for v in VIEWS[1:]}
        cur = dict.fromkeys(VIEWS, start)
        def decision(z):
            x = features(cur, ref, .073, z)
            self.assertEqual(len(x), len(FEATURES))
            return predict(model, x)
        self.assertEqual(decision(.100), "retry")
        cur["right"] = np.full_like(start, 82)
        self.assertEqual(decision(.100), "reobserve")
        self.assertEqual(decision(.153), "retry")
        cur.update(dict.fromkeys(VIEWS, cur["right"]))
        self.assertEqual(decision(.153), "safe_hold")


if __name__ == "__main__":
    unittest.main()
