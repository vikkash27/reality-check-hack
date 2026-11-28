import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from challenger import VisionIK
from export_release import HERE, write_snapshot
from kinematics import HOME, TABLE_Z, arm, wrist_camera
from parameters import load_parameters
from vision import wrist_washer


HOME_STATE = {'ee_pos': arm(HOME)[0],
              'ee_quat': [-.003997409131984875, .006454014603195057,
                          .9999706396870081, -.001042199447949905]}


def ring_image(parts):
    image = np.full((360, 640, 3), 60, np.uint8)
    centre, axes, focal = wrist_camera(HOME_STATE)
    angles = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    for xy, outer, inner in parts:
        for radius, colour in ((outer, 180), (inner, 60)):
            points = np.column_stack([xy[0] + radius * np.cos(angles),
                                      xy[1] + radius * np.sin(angles),
                                      np.full(len(angles), TABLE_Z + .005)])
            camera_points = (points - centre) @ axes
            uv = np.column_stack([319.5 + focal * camera_points[:, 0] / camera_points[:, 2],
                                  179.5 - focal * camera_points[:, 1] / camera_points[:, 2]])
            cv2.fillPoly(image, [np.rint(uv).astype(np.int32)], (colour,) * 3)
    return image


class WasherVisionTests(unittest.TestCase):
    def test_live_wrist_locates_large_ring_and_rejects_small_nut(self):
        target = np.array([.65, -.30])
        clutter = ([.73, -.36], .016, .008)
        image = ring_image([(target, .03, .017), clutter])
        np.testing.assert_allclose(wrist_washer(image, HOME_STATE, None), target, atol=.002)
        self.assertIsNone(wrist_washer(ring_image([clutter]), HOME_STATE, None))

    def test_far_prior_does_not_retarget_a_different_part(self):
        image = ring_image([([.65, -.30], .03, .017)])
        self.assertIsNone(wrist_washer(image, HOME_STATE, np.array([.4, -.1])))


class WasherControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.template = json.loads((HERE / 'release_template.json').read_text())

    def load(self, template):
        write_snapshot(self.tmp.name, template)
        with patch.dict('os.environ', {'RC_WEIGHTS_DIR': self.tmp.name}):
            policy = VisionIK()
            policy.load()
        return policy

    def test_schema1_snapshot_preserves_bolt_only_behavior(self):
        self.template.pop('washer_control')
        self.template['schema_version'] = 1
        policy = self.load(self.template)
        self.assertIsNone(policy.parameters.washer)
        action = policy.act({'episode_id': 'legacy', 'step': 0,
                             'instruction': 'Put the washer in the tray.'})
        self.assertTrue(all(row['values'] == [0.] * 6 for row in action['actions']))

    def test_washer_snapshot_controls_grasp_height_and_tray_clearance_heading(self):
        self.template['washer_control'] = [.117, .18, .001]
        policy = self.load(self.template)
        obs = {'episode_id': 'washer', 'step': 0, 'instruction': 'Put the washer in the tray.',
               'images': {'right': '', 'wrist': ''}, 'goal': {'right': '', 'wrist': ''},
               'proprio': HOME_STATE | {'gripper': .45}}
        with patch('challenger.decode', return_value=None), \
                patch('challenger.wrist_washer', return_value=np.array([.65, -.3])), \
                patch('challenger.detect_tray', return_value=(np.array([.6, .08]), .2)), \
                patch('challenger.side_target') as side, \
                patch('challenger.servo', return_value=np.zeros(6)) as servo:
            policy.act(obs)
            side.assert_not_called()
            policy.stage = 'descend'
            policy.act(obs | {'step': 6})
            self.assertAlmostEqual(servo.call_args.args[1][2], TABLE_Z + .117)
            policy.stage = 'lower'
            policy.act(obs | {'step': 12})
            self.assertAlmostEqual(servo.call_args.args[1][2], TABLE_Z + .18)
            # Palm X is perpendicular to the tray axis; finger opening (Y)
            # consequently follows the long axis, modulo jaw symmetry.
            heading = servo.call_args.args[2]
            self.assertAlmostEqual(abs(np.sin(heading - .2)), 1.)

    def test_invalid_washer_calibration_rejected(self):
        for values in ([.10, .17, .002], [.116, .13, .002], [.116, .17, .02]):
            self.template['washer_control'] = values
            with self.assertRaisesRegex(RuntimeError, 'washer calibration'):
                self.load(self.template)


if __name__ == '__main__':
    unittest.main()
