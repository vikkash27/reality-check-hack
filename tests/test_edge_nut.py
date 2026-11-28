import math
import sys
from pathlib import Path
from unittest import SkipTest, TestCase
from unittest.mock import patch


class EdgeNutRecoveryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
            import numpy as np
        except ImportError as exc:
            raise SkipTest("Edge nut tests use the native OpenCV environment") from exc
        calibration = Path(__file__).resolve().parents[1] / "evaluation/challengers/vision_ik"
        with patch.object(sys, "path", [str(calibration), *sys.path]):
            from evaluation.challengers.fixture import edge_nut, perception
            from kinematics import HOME, TABLE_Z, arm
        cls.np, cls.edge, cls.perception = np, edge_nut, perception
        cls.HOME, cls.TABLE_Z, cls.arm = HOME, TABLE_Z, staticmethod(arm)

    def reset(self, prior, strategy="nudge", fixture=None, bolt=None):
        recovery = self.edge.EdgeNutRecovery(strategy)
        obs = {"step": 40, "proprio": {"ee_pos": list(self.arm(self.HOME)[0])}}
        with patch.object(self.perception, "fixture_targets", return_value=fixture), \
                patch.object(self.perception, "locate_part", return_value=bolt):
            recovery.reset(obs, self.HOME, prior=prior)
        return recovery, obs

    def edge_prior(self, yaw=.1):
        return {"xy": self.np.array([.82, -.21]), "yaw": yaw, "pose": "on_edge", "source": "wrist"}

    def test_push_avoids_fixture_footprint(self):
        np = self.np
        xy = np.array([.82, -.21])
        # A fixture just past the nut along +x blocks that sweep, so it must push toward -x.
        fixture = (np.array([.82 + .125 + .08, -.21]), 0.)
        plan = self.edge.plan_push(xy, 0., fixture)
        self.assertLess(plan["direction"][0], 0)
        self.assertGreater(plan["margin"], .005)
        np.testing.assert_allclose(plan["landing"], xy + self.edge.LAND * plan["direction"])

    def test_push_avoids_bolt_half_plane_and_obstacles(self):
        np = self.np
        xy = np.array([.80, -.21])
        plan = self.edge.plan_push(xy, math.pi, None)
        self.assertGreater(plan["start"][0], self.edge.BOLT_X - .04)
        blocked = self.edge.plan_push(np.array([.86, -.21]), 0., None, [np.array([.92, -.21])])
        self.assertLess(blocked["direction"][0], 0)

    def test_box_clearance_sign(self):
        np = self.np
        inside = self.edge.box_clearance([[0., 0.]], np.zeros(2), 0.)
        outside = self.edge.box_clearance([[.2, 0.]], np.zeros(2), 0.)
        self.assertLess(inside[0], 0)
        self.assertAlmostEqual(outside[0], .2 - .125)

    def test_fixture_frame_inverts_perception_offsets(self):
        np = self.np
        origin, yaw = np.array([.69, -.05]), -1.3
        rot = self.edge.rz(yaw)[:2, :2]
        targets = {"hole_xy": origin + rot @ [.0072, .0035], "fixture_yaw": yaw}
        got_origin, got_yaw = self.edge.fixture_frame(targets)
        np.testing.assert_allclose(got_origin, origin, atol=1e-12)
        self.assertEqual(got_yaw, yaw)

    def test_wrist_prior_plans_and_aligns_closing_axis_with_nut_axis(self):
        np = self.np
        recovery, _ = self.reset(self.edge_prior(.3))
        self.assertEqual(recovery.stage, "approach")
        h = recovery.work_heading
        palm_y = np.array([math.sin(h), -math.cos(h)])
        self.assertAlmostEqual(abs(palm_y @ recovery.plan["direction"]), 1., places=9)
        goal, _, grip = recovery._waypoint()
        self.assertEqual(grip, 0.)
        recovery.stage = "push"
        pad = recovery._waypoint()[0][2] - self.TABLE_Z - self.edge.CLOSED_REACH
        # Above the ~13 mm tip-versus-slide height, below the 46 mm top of the standing nut.
        self.assertGreater(pad, .015)
        self.assertLess(pad, .040)

    def test_actions_are_bounded_increments_and_idempotent(self):
        np = self.np
        for strategy in ("nudge", "regrasp"):
            recovery, obs = self.reset(self.edge_prior(), strategy)
            first = recovery.act(obs)
            self.assertIs(first, recovery.act(obs))
            self.assertEqual(first["type"], "action_chunk")
            self.assertLessEqual(len(first["actions"]), 16)
            total = np.zeros(6)
            for row in first["actions"]:
                values = np.asarray(row["values"])
                self.assertEqual(values.shape, (6,))
                self.assertTrue(np.isfinite(values).all())
                self.assertLessEqual(np.abs(values).max(), .0251)
                self.assertTrue(0. <= row["gripper"] <= 1.)
                total += values
            np.testing.assert_allclose(recovery.command, self.HOME + total, atol=1e-12)

    def test_lying_nut_hands_over_immediately(self):
        prior = dict(self.edge_prior(), pose="lying")
        recovery, _ = self.reset(prior)
        self.assertTrue(recovery.done)
        self.assertFalse(recovery.failed)
        self.np.testing.assert_allclose(recovery.nut_xy, prior["xy"])

    def test_missing_nut_fails_with_open_zero_hold(self):
        recovery, obs = self.reset(None)
        self.assertTrue(recovery.failed)
        self.assertEqual(recovery.reason, "nut unobserved")
        for row in recovery.act(obs)["actions"]:
            self.assertEqual(row["values"], [0.] * 6)
            self.assertEqual(row["gripper"], 1.)

    def test_side_prior_waits_for_wrist_observation(self):
        prior = dict(self.edge_prior(), source="side")
        recovery, _ = self.reset(prior)
        self.assertEqual(recovery.stage, "observe")

    def test_strategy_is_validated(self):
        with self.assertRaises(ValueError):
            self.edge.EdgeNutRecovery("throw")

    def test_lying_reset_goes_straight_to_nut_skill(self):
        skill = self.edge.EdgeAwareNutSkill()
        part = {"xy": self.np.array([.82, -.21]), "yaw": 0., "pose": "lying", "source": "side"}
        with patch.object(self.perception, "locate_part", return_value=part), \
                patch("evaluation.challengers.fixture.nut.NutSkill.reset") as reset:
            skill.reset({"step": 0}, self.HOME)
        self.assertEqual(skill.phase, "nut")
        self.assertIsNone(skill.recovery)
        reset.assert_called_once()
