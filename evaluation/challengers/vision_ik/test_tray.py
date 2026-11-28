import unittest

import cv2
import numpy as np

from kinematics import TABLE_Z
from tray import detect_tray, goal_wrist_camera


def block_image(origin, fixture_yaw):
    """Render only the public block's top outline, with no simulator state."""
    c, s = np.cos(fixture_yaw), np.sin(fixture_yaw)
    local = np.array([[-.026, -.115], [.125, -.115], [.125, .115], [-.026, .115]])
    xy = local @ np.array([[c, s], [-s, c]]) + origin
    centre, axes, focal = goal_wrist_camera()
    camera_xyz = (np.column_stack([xy, np.full(4, TABLE_Z + .115)]) - centre) @ axes
    uv = np.column_stack([319.5 + focal * camera_xyz[:, 0] / camera_xyz[:, 2],
                          179.5 - focal * camera_xyz[:, 1] / camera_xyz[:, 2]])
    image = np.zeros((360, 640, 3), np.uint8)
    cv2.fillConvexPoly(image, np.rint(uv).astype(np.int32), (220, 180, 55))
    return image


class TrayTests(unittest.TestCase):
    def test_observed_fixture_translation_and_rotation_move_target(self):
        for origin, yaw in [([.57, .02], -1.35), ([.62, -.01], -1.75)]:
            result = detect_tray(None, None, goal_wrist=block_image(origin, yaw))
            self.assertIsNotNone(result)
            centre, heading = result
            expected = np.array(origin) - .0735 * np.array([np.cos(yaw), np.sin(yaw)])
            np.testing.assert_allclose(centre, expected, atol=.004)
            self.assertAlmostEqual(heading, yaw + np.pi / 2, delta=.02)

    def test_blank_and_unchanged_images_do_not_invent_a_tray(self):
        blank = np.zeros((360, 640, 3), np.uint8)
        self.assertIsNone(detect_tray(blank, blank, goal_wrist=blank))
        self.assertIsNone(detect_tray(blank, blank))

    def test_short_cyan_edge_is_not_the_known_block_edge(self):
        image = np.zeros((360, 640, 3), np.uint8)
        image[150:175, 280:310] = (220, 180, 55)
        self.assertIsNone(detect_tray(None, None, goal_wrist=image))


if __name__ == '__main__':
    unittest.main()
