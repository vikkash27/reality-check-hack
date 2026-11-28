"""Regressions for split ownership, counterfactual pairing, and terminal horizon filtering."""

import copy
import importlib.util
import json
import unittest
from collections import Counter

from data_pipeline.nut_teacher.common import HERE, ROLES, SEEDS
from data_pipeline.nut_teacher.panel import identities
from data_pipeline.sim.seeds import check_seed


class PanelTests(unittest.TestCase):
    def test_frozen_parent_ownership(self):
        panel = json.loads((HERE / "evidence/panel.json").read_text())
        self.assertEqual([r["seed"] for r in panel["cases"]], list(SEEDS))
        self.assertFalse(set(SEEDS).intersection(panel["excluded_seed_ids"]))
        self.assertEqual(
            sorted(Counter(r["room"] for r in panel["cases"]).values()), [6] * 4
        )
        for c in panel["cases"]:
            check_seed(c["seed"])
            self.assertEqual(c["split"], "train")
            a, b = [c["specs"][s] for s in ("24", "36")]
            self.assertEqual(a["parts"], b["parts"])
            self.assertNotEqual(a["goals"], b["goals"])
            self.assertNotEqual(a["instructions"], b["instructions"])

    def test_identity_index(self):
        seeds, states = set(), set()
        identities(
            [
                {"state": "a" * 64, "parent": 123},
                {"parent": "task:456"},
                {"seed": 789, "initial_state": [0.0] * 7},
                {"seeds": [1, 2]},
            ],
            seeds,
            states,
        )
        self.assertEqual(seeds, {1, 2, 123, 456, 789})
        self.assertEqual(states, {"a" * 64})


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("numpy", "PIL")), "practice dependencies"
)
class CaptureTests(unittest.TestCase):
    def test_terminal_window_boundaries(self):
        from data_pipeline.nut_teacher.replay import complete_frames

        self.assertEqual(complete_frames([0, 8, 16, 24, 32], 32), {0, 8, 16})
        self.assertEqual(complete_frames([0, 8], 15), set())

    def test_each_goal_view_must_change_and_current_views_must_match(self):
        from data_pipeline.nut_teacher.replay import verify_pair

        a = {
            "seed": 123,
            "size": 24,
            "instruction": "M24",
            "initial": {
                "physics": "p",
                "proprio": [1.0],
                "images": dict.fromkeys(ROLES, "i"),
                "goal": dict.fromkeys(ROLES, "a"),
            },
        }
        b = copy.deepcopy(a)
        b.update(size=36, instruction="M36")
        b["initial"]["goal"] = dict.fromkeys(ROLES, "b")
        verify_pair(a, b)
        b["initial"]["goal"]["right"] = "a"
        with self.assertRaisesRegex(ValueError, "goal"):
            verify_pair(a, b)
        b["initial"]["images"]["left"] = "other"
        with self.assertRaisesRegex(ValueError, "Current"):
            verify_pair(a, b)

    def test_source_ambiguity(self):
        import numpy as np

        from data_pipeline.nut_teacher.capture import source_label

        centers = {
            "m24": np.array([0.5, 0.1]),
            "m36": np.array([0.51, 0.1]),
            "decoy": np.array([0.7, 0.1]),
        }
        diag = {"placements": [{"source_xy": [0.5, 0.1]}]}
        self.assertEqual(source_label(diag, centers, "m24")["status"], "ambiguous")
        diag["placements"][0]["source_xy"] = [0.7, 0.1]
        self.assertEqual(source_label(diag, centers, "m24")["status"], "wrong source")
