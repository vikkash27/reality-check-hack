import unittest

import numpy as np

from data_pipeline.expanded_native.collect import condition_pairs
from data_pipeline.expanded_native.mixed import (
    HELD_OUT_GOALS,
    RESERVED_COMBINATIONS,
    SPOT_ORDERS,
    TRAIN,
    plan,
)


class MixedCurriculumTests(unittest.TestCase):
    def test_training_layouts_cover_positions_without_reserved_goal_combinations(self):
        permutations = set()
        seen = set()
        for seed in TRAIN:
            parts, goals, _ = plan(seed)
            permutations.add(tuple(tuple(part["spawn"]["xy"]) for part in parts))
            by_name = {part["id"]: part for part in parts}
            for target, _, _, family in goals:
                part = by_name[target]
                seen.add((part["part"], part["spawn"]["pose"], family))
        self.assertEqual(permutations, set(SPOT_ORDERS))
        self.assertTrue(set(HELD_OUT_GOALS).isdisjoint(seen))
        self.assertIn(("nut_m24", "on_edge", "nut_pocket"), seen)
        self.assertIn(("bolt_m16x50", "leaning", "bolt_bore"), seen)
        for seed in RESERVED_COMBINATIONS:
            with self.assertRaises(ValueError):
                plan(seed)

    def test_small_applied_differences_can_make_distinct_destination_paths(self):
        current = {"wrist": "x", "left": "y", "right": "z"}
        left_goal = {"wrist": "a", "left": "b", "right": "c"}
        right_goal = {"wrist": "f", "left": "g", "right": "h"}
        rows = [
            {
                "accepted": True,
                "parent": parent,
                "scene_group": "shared",
                "retry_start": None,
                "reset_views": {
                    "current": current,
                    "goals": goal,
                    "proprio": "same",
                    "instruction": parent,
                },
            }
            for parent, goal in (("tray", left_goal), ("bore", right_goal))
        ]
        tray, bore = np.zeros((32, 7)), np.zeros((32, 7))
        bore[16:, 0] = 0.004
        (pair,) = condition_pairs(
            rows, {"tray": {"action": tray}, "bore": {"action": bore}}
        )
        self.assertEqual(pair["first_16_joint_difference_rad"], 0)
        self.assertAlmostEqual(pair["max_commanded_target_difference_rad"], 0.064)


if __name__ == "__main__":
    unittest.main()
