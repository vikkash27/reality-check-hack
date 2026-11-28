"""Regression checks for the split, contact gate, and weight-driven action semantics."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

VISION = all(importlib.util.find_spec(m) for m in ("cv2", "numpy"))


class PanelTests(unittest.TestCase):
    def test_confirmation_never_reuses_screen_or_final(self):
        from data_pipeline.transfer_world.catalog import cases
        from training.learned_control.panel import CONFIRMATION, PANEL

        by_id = {c.case_id: c for c in cases()}
        self.assertFalse({t.parent for t in PANEL} & {t.parent for t in CONFIRMATION})
        for bank in (PANEL, CONFIRMATION):
            self.assertEqual(len(set(t.name for t in bank)), 12)
            for i, t in enumerate(bank):
                self.assertIn(by_id[t.parent].split, ("development", "validation"))
                self.assertEqual(by_id[t.parent].family, by_id[bank[i ^ 1].parent].family)


@unittest.skipUnless(VISION, "requires NumPy and OpenCV")
class StudentTests(unittest.TestCase):
    def test_reject_leaking_scene_even_under_a_different_parent(self):
        from training.learned_control.fit import verify_split

        row = dict(split="train", catalog_split="development", parent="branch", scene_group="scene")
        with self.assertRaises(ValueError):
            verify_split(row, {"scene"})
        with self.assertRaises(ValueError):
            verify_split(dict(row, split="validation"), set())

    def test_closing_uses_dwell_despite_contact_displacement(self):
        import numpy as np
        from training.learned_control.policy import LearnedController, PHASES
        from evaluation.challengers.vision_ik.kinematics import HOME, arm

        with tempfile.TemporaryDirectory() as work:
            model = Path(work) / "model.npz"
            np.savez(model, coef=np.zeros((7, 4, 4)), vocabulary=[], dwell=[12]*7)
            controller = LearnedController(model)
        palm = arm(HOME)[0]
        controller.command = HOME.copy()
        controller.heading = 0.
        controller.plan = np.tile(np.r_[palm, 0.], (7, 1))
        controller.index = PHASES.index("close")
        controller.status = "close"
        obs = {"proprio": {"ee_pos": palm + [0, 0, .011], "joint_pos": HOME}}
        for expected in ("close", "close", "lift"):
            actions = controller.act(obs)
            self.assertEqual(controller.status, expected)
            self.assertEqual(actions.shape, (4, 7))
            self.assertTrue(np.all(actions[:, -1] == 0))
            self.assertLessEqual(np.abs(actions[:, :6]).max(), .018001)

    def test_weight_change_changes_arm_and_absolute_aperture(self):
        import numpy as np
        from training.learned_control.policy import LearnedController
        from evaluation.challengers.vision_ik.kinematics import HOME, arm

        palm = arm(HOME)[0]
        obs = dict(proprio=dict(joint_pos=HOME, ee_pos=palm), instruction="Move the red piece",
                   images={}, goal={})
        points = {key: np.array([.6, 0., -.15]) for key in ("images", "goal")}
        rows = []
        with tempfile.TemporaryDirectory() as work, patch(
                "training.learned_control.policy.landmarks", return_value=points):
            path = Path(work) / "model.npz"
            for offset, aperture in ((.08, .75), (-.08, .25)):
                weights = np.zeros((7, 4, 4))
                weights[:, 0] = np.r_[palm + [offset, 0, 0], aperture]
                np.savez(path, coef=weights, vocabulary=[], dwell=[12]*7)
                rows.append(LearnedController(path).act(obs))
        self.assertFalse(np.allclose(rows[0][:, :6], rows[1][:, :6]))
        np.testing.assert_allclose(rows[0][:, 6], .75)
        np.testing.assert_allclose(rows[1][:, 6], .25)
