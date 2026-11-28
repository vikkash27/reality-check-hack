"""Focused checks for the eval-only guard, with the pinned kit export on PYTHONPATH."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import cv2
    import numpy as np
    from evaluation.challengers.grasp_evidence import guard as g
except ImportError:
    g = None


@unittest.skipIf(g is None, "requires the isolated grey-kit export and OpenCV")
class GuardTests(unittest.TestCase):
    def test_ambiguous_and_unmatched_rgb(self):
        current = np.zeros((360, 640, 3), np.uint8)
        for xy in [[.60, -.25], [.79, -.35]]:
            eye, axes, focal = g.right_camera()
            local = (np.r_[xy, g.TABLE_Z + .014] - eye) @ axes
            uv = np.rint(local[:2] / local[2] * [focal, -focal] + [319.5, 179.5]).astype(int)
            cv2.ellipse(current, tuple(uv), (19, 8), 0, 0, 360, (180, 180, 180), -1)
        goal = np.zeros_like(current)
        self.assertEqual(len(g.sources(current, goal, "bolt")), 2)
        self.assertEqual(g.sources(current, current.copy(), "bolt"), [])
        model = SimpleNamespace(act=lambda _: self.fail("ambiguous pixels must abstain"))
        guard = g.AcquisitionGuard(model, SimpleNamespace(heights={"descend": .145}))
        with patch.object(g, "decode", side_effect=lambda x: x):
            response = guard.act({"episode_id": "id", "step": 0, "instruction": "Put the bolt in the tray.",
                                  "images": {"right": current}, "goal": {"right": goal}, "proprio": {"ee_pos": [0., 0., 0.]}})
        self.assertEqual(guard.reason, "ambiguous_source")
        self.assertTrue(all(a["gripper"] == 1. and not any(a["values"]) for a in response["actions"]))

    def test_proposed_close_depends_on_alignment_at_identical_pixels(self):
        # Construct a synthetic, downward-facing grasp. Near and far share
        # every image, visual estimate, commanded target, joints and proposal.
        rotation = np.diag([1., -1., -1.])
        target = np.array([.65, -.24])
        height = .14
        xyz = np.r_[target, g.TABLE_Z + height]
        proposed = {"type": "joint_delta", "values": [0.] * 6, "gripper": 0.}
        params = SimpleNamespace(heights={"descend": height})
        results = []
        for offset in [0., .09]:
            learner = SimpleNamespace(act=lambda _: proposed)
            guard = g.AcquisitionGuard(learner, params)
            obs = {"images": {"right": "same-right", "wrist": "same-wrist"}, "goal": {"right": "same-goal"},
                   "instruction": "Put the bolt in the tray.", "episode_id": "test", "step": 0,
                   "proprio": {"joint_pos": g.HOME, "ee_pos": xyz + [offset, 0, 0], "gripper": 1.}}
            with patch.object(g, "decode", side_effect=lambda x: x), patch.object(g, "sources", return_value=[target]), \
                    patch.object(g, "wrist_target", return_value=(target, 0.)), \
                    patch.object(g, "arm", return_value=(xyz, rotation, None)):
                result = guard.act(obs)
                self.assertIs(guard.act(obs), result)
                results.append((guard.source, result.get("actions", [result])[0]["gripper"]))
        self.assertEqual(results, [("learner", 0.), ("geometry", 1.)])

    def test_qualified_and_compound_requests_abstain(self):
        for text in ["Put the larger bolt in the tray.", "Put the nut and bolt in the tray.",
                     "Put the bolt in the pocket."]:
            self.assertIsNone(g.request(text))
        self.assertEqual(g.request("Pick up the washer and place it in the tray."), "washer")
