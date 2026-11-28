import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from challenger import VisionIK
from export_release import HERE, write_snapshot
from kinematics import HOME, TABLE_Z, arm
from parameters import load_parameters
from tray import goal_wrist_camera


class ParameterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.template = json.loads((HERE / 'release_template.json').read_text())

    def test_missing_empty_and_bad_config_fail_without_fallback(self):
        for directory in (self.root / 'missing', self.root):
            with patch.dict('os.environ', {'RC_WEIGHTS_DIR': str(directory)}):
                with self.assertRaisesRegex(RuntimeError, 'calibration could not load'):
                    VisionIK().load()
        write_snapshot(self.root)
        (self.root / 'config.json').write_text('{broken')
        with self.assertRaises(RuntimeError):
            load_parameters(self.root)

    def test_malformed_numeric_calibration_is_rejected(self):
        write_snapshot(self.root)
        arrays = {key: np.array(self.template[key], dtype=float)
                  for key in ('stage_heights', 'goal_arm_q', 'control', 'washer_control')}
        for key, bad in [('goal_arm_q', np.zeros(5)), ('control', np.full(8, np.nan)),
                         ('stage_heights', np.zeros(9)), ('control', np.ones(8, dtype=object))]:
            with self.subTest(key=key, dtype=str(bad.dtype)):
                np.savez(self.root / 'calibration.npz', **(arrays | {key: bad}))
                with self.assertRaises(RuntimeError):
                    load_parameters(self.root)

    def test_snapshot_tuning_changes_actual_waypoint_and_chunk(self):
        self.template['stage_heights'][0] = .24
        self.template['control'][2] = 4
        self.template['goal_arm_q'][0] += .01
        write_snapshot(self.root, self.template)
        with patch.dict('os.environ', {'RC_WEIGHTS_DIR': str(self.root)}):
            policy = VisionIK()
            policy.load()
        obs = dict(episode_id='calibration', step=0, instruction='Put the bolt in the tray.',
                   images={'right': '', 'wrist': ''}, goal={'right': '', 'wrist': ''},
                   proprio={'ee_pos': arm(HOME)[0], 'gripper': .25})
        with patch('challenger.decode', return_value=None), \
                patch('challenger.side_target', return_value=np.array([.54, -.2])), \
                patch('challenger.wrist_target', return_value=None), \
                patch('challenger.detect_tray', return_value=(np.array([.6, .08]), 0.)) as detect, \
                patch('challenger.servo', return_value=np.zeros(6)) as servo:
            response = policy.act(obs)
        self.assertEqual(len(response['actions']), 4)
        np.testing.assert_allclose(servo.call_args.args[1], [.54, -.2, TABLE_Z+.24])
        np.testing.assert_array_equal(detect.call_args.kwargs['goal_arm_q'], self.template['goal_arm_q'])
        loaded_camera = goal_wrist_camera(policy.parameters.goal_arm_q)
        self.assertGreater(np.linalg.norm(loaded_camera[0] - goal_wrist_camera()[0]), .001)

    def test_default_mount_is_weights_and_explicit_override_is_honoured(self):
        with patch.dict('os.environ', {}, clear=True), patch('parameters.Path') as path:
            path.return_value.__truediv__.return_value.read_text.side_effect = OSError('missing')
            with self.assertRaises(RuntimeError):
                load_parameters()
            path.assert_called_once_with('/weights')
        write_snapshot(self.root)
        with patch.dict('os.environ', {'RC_WEIGHTS_DIR': str(self.root)}):
            self.assertEqual(load_parameters().heights['lower'], .143)


if __name__ == '__main__':
    unittest.main()
