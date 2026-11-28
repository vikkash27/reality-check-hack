import unittest
import tempfile
from unittest.mock import patch

import numpy as np

from challenger import VisionIK
from kinematics import HOME, TABLE_Z, arm, on_plane, right_camera
from vision import side_target
from export_release import write_snapshot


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
        weights = tempfile.TemporaryDirectory()
        self.addCleanup(weights.cleanup)
        write_snapshot(weights.name)
        environment = patch.dict('os.environ', {'RC_WEIGHTS_DIR': weights.name})
        environment.start()
        self.addCleanup(environment.stop)
        self.policy = VisionIK()
        self.policy.load()
        self.obs = dict(episode_id="a", step=0, instruction="Put the bolt in the tray.",
                        images={"right": "", "wrist": ""}, goal={"right": "", "wrist": ""},
                        proprio={"ee_pos": arm(HOME)[0], "gripper": .25})

    @patch('challenger.detect_tray', return_value=(np.array([.60, .08]), 0.))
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

    @patch('challenger.detect_tray', return_value=None)
    @patch('challenger.side_target', return_value=np.array([.53, -.19]))
    @patch('challenger.decode', return_value=None)
    def test_missing_destination_does_not_attempt_pickup(self, *_):
        response = self.policy.act(self.obs)
        self.assertEqual(self.policy.stage, 'missing')
        self.assertTrue(all(a['values'] == [0.] * 6 and a['gripper'] == 1.
                            for a in response['actions']))

    @patch('challenger.servo', return_value=np.zeros(6))
    @patch('challenger.wrist_target', return_value=(np.array([.54, -.20]), 2.8))
    @patch('challenger.detect_tray', return_value=(np.array([.60, .08]), 0.))
    @patch('challenger.side_target', return_value=np.array([.53, -.19]))
    @patch('challenger.decode', return_value=None)
    def test_placement_releases_then_retracts_with_open_gripper(self, *_):
        self.policy.act(self.obs)
        sequence = [
            (6, [.54, -.20, TABLE_Z+.22], 'descend', 1.),
            (12, [.54, -.20, TABLE_Z+.129], 'close', 1.),
            (18, [.54, -.20, TABLE_Z+.129], 'close', 0.),
            (36, [.54, -.20, TABLE_Z+.129], 'lift', 0.),
            (42, [.54, -.20, TABLE_Z+.29], 'transfer', 0.),
            (48, [.60, .08, TABLE_Z+.29], 'lower', 0.),
            (54, [.60, .08, TABLE_Z+.143], 'release', 0.),
            (60, [.60, .08, TABLE_Z+.143], 'release', 1.),
            (72, [.60, .08, TABLE_Z+.143], 'retreat', 1.),
            (78, [.60, .08, TABLE_Z+.29], 'finished', 1.),
            (84, [.60, .08, TABLE_Z+.29], 'finished', 1.),
        ]
        for step, position, stage, grip in sequence:
            action = self.policy.act(self.obs | {'step': step, 'proprio': {'ee_pos': position, 'gripper': .25}})
            self.assertEqual(self.policy.stage, stage)
            self.assertTrue(all(a['gripper'] == grip for a in action['actions']))

    @patch('challenger.detect_tray', return_value=(np.array([.60, .08]), 0.))
    @patch('challenger.wrist_target', return_value=(np.array([.54, -.20]), 2.8))
    @patch('challenger.side_target', return_value=np.array([.53, -.19]))
    @patch('challenger.decode', return_value=None)
    def test_unreachable_descent_times_out_to_retraction(self, *_):
        self.policy.act(self.obs)
        self.policy.stage = 'descend'
        self.policy.stage_step = 0
        self.policy.act(self.obs | {'step': 156})
        self.assertEqual(self.policy.stage, 'retry')
        action = self.policy.act(self.obs | {'step': 162})
        self.assertTrue(all(a['gripper'] == 1. for a in action['actions']))
        self.policy.act(self.obs | {'step': 312})
        self.assertEqual(self.policy.stage, 'missing')
        action = self.policy.act(self.obs | {'step': 318})
        self.assertTrue(all(a['values'] == [0.] * 6 and a['gripper'] == 1.
                            for a in action['actions']))

    @patch('challenger.detect_tray', return_value=(np.array([.60, .08]), 0.))
    @patch('challenger.wrist_target', return_value=(np.array([.54, -.20]), 2.8))
    @patch('challenger.side_target', return_value=np.array([.53, -.19]))
    @patch('challenger.decode', return_value=None)
    def test_contact_displacement_during_close_still_allows_lift(self, *_):
        self.policy.act(self.obs)
        self.policy.stage = 'close'
        self.policy.stage_step = 12
        state = {'ee_pos': [.54, -.20, TABLE_Z+.14], 'gripper': .25}
        self.policy.act(self.obs | {'step': 36, 'proprio': state})
        self.assertEqual(self.policy.stage, 'lift')

    @patch('challenger.detect_tray', return_value=(np.array([.60, .08]), 0.))
    @patch('challenger.wrist_target', return_value=(np.array([.54, -.20]), 2.8))
    @patch('challenger.side_target', return_value=np.array([.53, -.19]))
    @patch('challenger.decode', return_value=None)
    def test_retry_preserves_object_prior_instead_of_redifferencing_arm(self, *_):
        self.policy.act(self.obs)
        prior = self.policy.target.copy()
        self.policy.stage = 'retry'
        state = {'ee_pos': [*prior, TABLE_Z+.25], 'gripper': 1.}
        self.policy.act(self.obs | {'step': 36, 'proprio': state})
        self.assertEqual(self.policy.stage, 'approach')
        self.assertFalse(self.policy.refined)
        np.testing.assert_array_equal(self.policy.target, prior)


if __name__ == '__main__':
    unittest.main()
