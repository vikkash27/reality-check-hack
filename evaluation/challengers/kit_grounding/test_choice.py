"""Focused tests for the exported participant. Add the export directory to PYTHONPATH."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

if find_spec("kit_choice") is None:
    raise unittest.SkipTest("Run with the staged participant on PYTHONPATH")

from kit_choice import choose, request


def nut(size, x, changed=1.0):
    return SimpleNamespace(kind="nut", size=size, changed=changed, xy=np.array([x, 0.]))


class Selection(unittest.TestCase):
    def test_language_is_a_complete_single_placement(self):
        self.assertEqual(request("Seat the M36 nut in its matching hex pocket."), "m36")
        self.assertEqual(request("Place the nut nearer the tray in its matching pocket."), "nearer")
        for text in ("Do not seat the M36 nut in its matching hex pocket.",
                     "Place the M24 nut into the M30 pocket.",
                     "Place the M16 nut in its matching pocket.",
                     "Seat the M24 nut in its matching pocket then move the bolt."):
            self.assertIsNone(request(text))

    def test_size_distance_and_goal_must_agree(self):
        tray = np.zeros(2)
        small, large = nut(24, .10, .02), nut(36, .21)
        inventory = [large, small]
        for selector in ("larger", "m36", "farther from"):
            self.assertIs(choose(selector, inventory, tray), large)
        for selector in ("smaller", "m24", "m30", "nearer"):
            self.assertIsNone(choose(selector, inventory, tray))
        small.changed, large.changed = 1., 0.
        for selector in ("smaller", "m24", "nearer"):
            self.assertIs(choose(selector, inventory, tray), small)

    def test_abstains_on_missing_comparison_ties_and_clutter(self):
        tray = np.zeros(2)
        for selector, candidates in [
            ("larger", [nut(36, .12)]), ("smaller", [nut(24, .1), nut(24, .3)]),
            ("nearer", [nut(24, .10), nut(36, .11)]),
            ("smaller", [nut(12, .10), nut(36, .3)]),
            ("m24", [nut(24, .1), nut(24, .3)]),
        ]:
            self.assertIsNone(choose(selector, candidates, tray))


class CounterfactualCameraTest(unittest.TestCase):
    def test_same_six_views_opposite_instruction(self):
        from data_pipeline.sim import engine
        from evaluation.challengers.kit_grounding.gate import environment
        from transfer_dispatch.policy import TransferDispatchPolicy

        eng = engine.load()
        env = environment(eng, "m36", "Place the larger nut in its matching pocket.")
        try:
            env.configure_episode("three_view", 1200, None)
            env.render = True
            raw = env.reset(918161, options={"profile": "public", "room": "real_cell"})
            packet = eng.schema.encode_obs(env.spec, 0, raw, 90)
            packet.pop("task_id", None)
            for instruction, expected in [
                ("Place the larger nut in its matching pocket.", "hex_m36"),
                ("Place the smaller nut in its matching pocket.", None),
                ("Seat the M24 nut in its matching hex pocket.", None),
                ("Seat the M30 nut in its matching hex pocket.", None),
            ]:
                policy = TransferDispatchPolicy()
                policy.load()
                action = policy.act(dict(packet, episode_id="anonymous", instruction=instruction))
                placements = policy.diagnostics().get("placements", [])
                self.assertEqual([p["seat"] for p in placements], [expected] if expected else [])
                if not expected:
                    self.assertTrue(all(not any(row["values"]) for row in action["actions"]))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
