import unittest

import numpy as np

from .readout import fit, sample
from .scenes import SPLITS, description, room


class NutReadoutTest(unittest.TestCase):
    def test_no_cross_split_or_request_layout_changes(self):
        all_seeds = [s for group in SPLITS.values() for s in group]
        self.assertEqual(len(all_seeds), len(set(all_seeds)))
        layouts = set()
        for group in SPLITS.values():
            self.assertEqual(len({room(s) for s in group}), 4)
            for seed in group:
                a, b = [description(seed, n) for n in (24, 36)]
                self.assertEqual(a["parts"], b["parts"])
                self.assertNotEqual(a["goals"], b["goals"])
                self.assertNotEqual(a["instructions"], b["instructions"])
                layouts.add(repr(a["parts"]))
        self.assertEqual(len(layouts), len(all_seeds))

    def test_bilinear_spatial_features(self):
        grid = np.arange(240).reshape(12, 20, 1)
        self.assertEqual(sample(grid, np.array([15.5, 15.5])), 0)
        self.assertEqual(sample(grid, np.array([31.5, 31.5])), 10.5)
        self.assertEqual(sample(grid, np.array([639, 383])), 239)

    def test_constant_channels_and_separable_heads(self):
        x = np.array([[1, -1], [1, 1]] * 4)
        mu, std, w, b = fit(x, [0, 1] * 4)
        np.testing.assert_array_equal(((x-mu)/std @ w+b) > .5, [False, True]*4)

    def test_frozen_paired_evidence(self):
        import json
        from pathlib import Path
        evidence = Path(__file__).parent / "evidence"
        data = json.loads((evidence / "dataset.json").read_text())["splits"]
        states = []
        for split, seeds in SPLITS.items():
            layouts = data[split]["layouts"]
            for seed in seeds:
                a, b = [r for r in layouts if r["parent"] == seed]
                self.assertEqual((a["state"], a["images"]), (b["state"], b["images"]))
                self.assertNotEqual(a["goal"], b["goal"])
                states.append(a["state"])
        self.assertEqual(len(states), len(set(states)))
        arms = json.loads((evidence / "paired.json").read_text())
        for arm in arms.values():
            self.assertEqual(len(arm), 16)
            for row, ref in zip(arm, arms["flux"]):
                for key in ("parent", "size", "initial_state", "wire_images"):
                    self.assertEqual(row[key], ref[key])
                self.assertTrue(row["clear"])
                self.assertIsNone(row["stop"])
                self.assertFalse(any(row["clamps"].values()))
        hashes = lambda arm: [r["action_sha256"] for r in arms[arm]]
        self.assertEqual(hashes("zero"), hashes("flux"))
        self.assertEqual(hashes("rgb"), hashes("flux"))
        self.assertNotEqual(hashes("flux-native_goal"), hashes("flux"))
