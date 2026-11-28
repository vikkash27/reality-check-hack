"""Grey-fastener waypoint experiment: declared layouts, landmark mapping and action packaging."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

VISION = all(importlib.util.find_spec(m) for m in ("cv2", "numpy"))


class LayoutTests(unittest.TestCase):
    def test_new_layouts_avoid_earlier_blocks_and_evaluation_banks(self):
        from data_pipeline.sim.seeds import check_seed
        from training.grey_waypoints.benchmark import donor, layouts

        cases = layouts("new")
        self.assertGreaterEqual(len(cases), 4)
        self.assertEqual({room for _, room in cases}, {"office", "workshop", "industrial_bay", "real_cell"})
        earlier = set(range(46200, 46204)) | set(range(46300, 46304)) | set(range(46400, 46404)) | set(range(46500, 46504))
        for i, (seed, _) in enumerate(cases):
            check_seed(seed)
            self.assertNotIn(seed, earlier)
            self.assertNotEqual(cases[donor(i)][0], seed)


@unittest.skipUnless(VISION, "requires NumPy and OpenCV")
class PolicyTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from training.learned_control.policy import PHASES

        self.np = np
        vocabulary = ["nut", "tray"]
        coef = np.zeros((len(PHASES), 4 + len(vocabulary), 4))
        for k in range(len(PHASES)):
            coef[k, 0] = [.6, 0., -.1, .5]
            coef[k, 1:4, :3] = np.eye(3) * .10
        self.tmp = tempfile.TemporaryDirectory()
        self.weights = Path(self.tmp.name) / "model.npz"
        np.savez(self.weights, coef=coef, vocabulary=vocabulary, dwell=np.full(len(PHASES), 12.))

    def tearDown(self):
        self.tmp.cleanup()

    def test_landmarks_use_localised_source_and_tray(self):
        from training.grey_waypoints.policy import NUT_TOP, TRAY_LIFT, landmarks

        placement = SimpleNamespace(part={"xy": self.np.array([.7, -.2]), "pose": "flat"},
                                    target=self.np.array([.5, .1]))
        points = landmarks(placement)
        self.np.testing.assert_allclose(points["images"], [.7, -.2, NUT_TOP["flat"]])
        self.np.testing.assert_allclose(points["goal"], [.5, .1, NUT_TOP["flat"] + TRAY_LIFT])

    def test_controller_emits_bounded_joint_delta_chunk(self):
        from evaluation.challengers.vision_ik.kinematics import HOME, arm
        from training.grey_waypoints.policy import GreyController, chunk

        controller = GreyController(self.weights)
        pos = arm(HOME)[0]
        controller.start({"images": pos + [.02, 0, -.05], "goal": pos}, "put the nut in the tray",
                         {"joint_pos": HOME})
        rows = controller.act({"proprio": {"joint_pos": HOME, "ee_pos": pos}})
        packet = chunk(rows)
        self.assertEqual(len(packet["actions"]), 4)
        for action in packet["actions"]:
            self.assertEqual(action["type"], "joint_delta")
            self.assertLessEqual(max(map(abs, action["values"])), .018 + 1e-9)
            self.assertTrue(0 <= action["gripper"] <= 1)

    def test_swapped_goal_replaces_only_goal_images(self):
        from training.grey_waypoints.policy import SwappedGoal

        seen = []
        inner = SimpleNamespace(load=lambda: None, act=seen.append, diagnostics=dict)
        SwappedGoal(inner, {"wrist": "donor"}).act({"goal": {"wrist": "own"}, "instruction": "x"})
        self.assertEqual(seen, [{"goal": {"wrist": "donor"}, "instruction": "x"}])


if __name__ == "__main__":
    unittest.main()
