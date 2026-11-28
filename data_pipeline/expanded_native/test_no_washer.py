"""Physical curriculum selection and ordering evidence."""

import unittest

from data_pipeline.expanded_native.no_washer import goal_assets, stage_class


class NonWasherSelectionTests(unittest.TestCase):
    def test_later_washer_goal_is_identified_even_with_bolt_primary(self):
        ep = {
            "target": "bolt",
            "scene_parts": [
                {"id": "one", "part": "bolt_m16x50"},
                {"id": "two", "part": "washer_m20"},
            ],
            "goals": [{"goal": {"part": "one"}}, {"goal": {"part": "two"}}],
        }
        self.assertEqual(goal_assets(ep), ["bolt_m16x50", "washer_m20"])

    def test_unexecuted_regrasp_description_does_not_promote_flat_pick(self):
        ep = {
            "family": "nut_pocket",
            "target": "nut",
            "goals": [{"goal": {"part": "nut"}}],
            "verified_edge_test_lift_m": 0.010,
            "verified_test_lift_m": 0.040,
            "retry_start": None,
        }
        self.assertEqual(
            stage_class(ep, {"edge_open", "edge_test_lift", "test_lift"}, False)[0],
            "common",
        )
        ep["verified_edge_test_lift_m"] = 0.035
        self.assertEqual(
            stage_class(ep, {"edge_open", "edge_test_lift", "test_lift"}, False)[0],
            "hard",
        )

    def test_multi_goal_success_needs_matching_independent_physics_evidence(self):
        releases = {
            stage: {"step": i, "bilateral_before_open": True}
            for stage, i in (("bolt", 120), ("nut", 360))
        }
        lifts = {"bolt": 0.045, "nut": 0.038}
        ep = {
            "family": "bolt_then_nut",
            "goals": [{"goal": {"part": s}} for s in ("bolt", "nut")],
            "trajectory_sha256": "example",
            "native_order_ok": True,
            "verified_test_lift_m": lifts,
            "bolt_to_nut_handoff_step": 150,
            "bolt_hold_before_handoff": 8,
            "hold_steps": 6,
        }
        with self.assertRaisesRegex(ValueError, "Missing independently accepted"):
            stage_class(ep, set(), False)
        ep["independent_audit"] = {
            "accepted": True,
            "trajectory_sha256": "example",
            "post_action_geometry_independently_verified": True,
            "verified_bilateral_lift_m": lifts,
            "release_geometry": releases,
            "transport_steps": {"bolt": 32, "nut": 50},
            "longest_bilateral_gap": {"bolt": 0, "nut": 0},
            "bolt_to_nut_handoff_step": 150,
            "guided_bolt_at_release": True,
            "bolt_hold_before_handoff": 8,
            "native_hold_steps": 6,
            "bolt_unmet_steps_after_handoff": 0,
            "max_displacement_m": {"bolt_after_handoff": 0.0002},
        }
        self.assertEqual(stage_class(ep, set(), False)[0], "hard")
        ep["independent_audit"]["bolt_unmet_steps_after_handoff"] = 1
        with self.assertRaisesRegex(ValueError, "not preserved"):
            stage_class(ep, set(), False)


if __name__ == "__main__":
    unittest.main()
