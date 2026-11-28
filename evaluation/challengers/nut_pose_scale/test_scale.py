"""Exercise the shipped overlay in isolation with the same dependencies as the policy."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .export import export


class ScaleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = export(Path(cls.tmp.name) / "participant")
        sys.path.insert(0, str(cls.source))
        import kit_choice
        cls.kit = kit_choice
        assert Path(kit_choice.__file__).resolve().parent == cls.source

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(cls.source))
        cls.tmp.cleanup()

    def test_thickness_tracks_axis_in_both_postures(self):
        for size in (24, 36):
            width, thickness = np.asarray(self.kit.NUT_MM[size]) / 1000
            vertices, poses, angles, heights = self.kit.nut_templates(size)
            flat = poses == "lying"
            np.testing.assert_allclose(np.ptp(vertices[flat, :, 2], axis=1), thickness)
            np.testing.assert_allclose(heights[flat] - self.kit.TABLE_Z, thickness / 2)
            np.testing.assert_allclose(heights[~flat] - self.kit.TABLE_Z, width / 2)
            axes = np.stack([np.cos(angles[~flat]), np.sin(angles[~flat]),
                             np.zeros(sum(~flat))], axis=1)
            np.testing.assert_allclose(np.ptp((vertices[~flat] * axes[:, None]).sum(2), axis=1),
                                       thickness)

    def test_uncertain_wrist_cannot_authorize_motion(self):
        pose = dict(xy=np.zeros(2), pose="on_edge", error_px=.8, margin_px=.1)
        with patch.object(self.kit.perception, "_wrist_blob", return_value=(None, None)), \
                patch.object(self.kit.perception, "_fit", return_value=pose), \
                patch("fixture.nut.flat_rim", return_value=None):
            self.assertIsNone(self.kit.wrist_pose({}, np.zeros(2), 24))

    def test_missing_wrist_evidence_cancels_stale_side_edge(self):
        from fastener_goals.policy import GroundedNut
        from kinematics import HOME, TABLE_Z
        from types import SimpleNamespace
        xy = np.array([.75, -.22])
        placement = SimpleNamespace(part=dict(xy=xy, pose="on_edge", yaw=0.),
                                    source=SimpleNamespace(size=24), target=xy,
                                    top=TABLE_Z+.115, yaw=0.)
        skill = GroundedNut()
        skill.reset_constraint({"step": 0}, HOME, placement)
        skill.refined = True
        with patch.object(self.kit, "wrist_pose", return_value=None):
            packet = skill.act(dict(step=32, proprio=dict(ee_pos=[*xy, TABLE_Z+.285])))
        self.assertTrue(skill.failed)
        self.assertEqual(skill.attempt, 0)
        self.assertTrue(all(row["gripper"] == 1. for row in packet["actions"]))
        self.assertEqual(skill.reason, "no local wrist refinement")


if __name__ == "__main__":
    unittest.main()
