import unittest
from unittest.mock import patch

import numpy as np

from challenger import VisionIK
from kinematics import HOME, arm, on_plane, right_camera
from vision import side_target


class GeometryTests(unittest.TestCase):
    def test_public_home_and_position_jacobian(self):
        pos, _, jac = arm(HOME)
        np.testing.assert_allclose(pos, [.5253924, -.0663827, .3974466], atol=2e-6)
        for i in range(6):
            dq = np.eye(6)[i] * 1e-5
            estimated = (arm(HOME + dq)[0] - arm(HOME - dq)[0]) / 2e-5
            np.testing.assert_allclose(jac[:3, i], estimated, atol=1e-7)

    def test_detection_moves_with_current_object(self):
        goal = np.zeros((360, 640, 3), dtype=np.uint8)
        goal[100:145, 300:380] = (220, 180, 55)
        self.assertIsNone(side_target(goal, goal))
        for u in (250, 410):
            current = goal.copy()
            current[170:181, u-15:u+16] = 190
            expected = on_plane([u, 175], right_camera(), -.173)[0, :2]
            np.testing.assert_allclose(side_target(current, goal), expected)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = VisionIK()
        self.policy.load()
        self.obs = dict(episode_id="a", step=0, instruction="Put the bolt in the tray.",
                        images={"right": "", "wrist": ""}, goal={"right": ""},
                        proprio={"ee_pos": arm(HOME)[0]})

    @patch('challenger.wrist_target', return_value=(np.array([.54, -.20]), 2.8))
    @patch('challenger.side_target', return_value=np.array([.53, -.19]))
    @patch('challenger.decode', return_value=None)
    def test_duplicate_does_not_advance_command_and_new_episode_resets(self, *_):
        action = self.policy.act(self.obs)
        self.assertTrue(all(np.max(np.abs(a["values"])) <= .03 for a in action["actions"]))
        self.assertTrue(any(np.any(a["values"]) for a in action["actions"]))
        self.policy.act(self.obs | {"step": 6})
        after = self.policy.command.copy()
        self.assertEqual(self.policy.act(self.obs), action)
        np.testing.assert_array_equal(self.policy.command, after)
        self.assertEqual(self.policy.act(self.obs | {"episode_id": "b"}), action)

    def test_other_instruction_has_no_arm_motion(self):
        response = self.policy.act(self.obs | {"instruction": "Put the washer in the tray."})
        for action in response["actions"]:
            self.assertEqual(action['values'], [0.] * 6)
            self.assertEqual(action['gripper'], 1.)


if __name__ == '__main__':
    unittest.main()
