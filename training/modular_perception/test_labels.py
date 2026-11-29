"""Cheap geometry and visibility contracts; no renderer or GPU required."""
import unittest
from types import SimpleNamespace
import numpy as np
from data_pipeline.modular_perception.capture import camera_projection, keypoint_visibility, parent_split, CLASSES


class LabelContracts(unittest.TestCase):
    def test_camera_axis_and_pixel_centres(self):
        model = SimpleNamespace(camera=lambda _: SimpleNamespace(id=0), cam_fovy=np.array([90.]))
        data = SimpleNamespace(cam_xmat=np.eye(3).reshape(1, 9), cam_xpos=np.zeros((1, 3)))
        xy, depth, calibration = camera_projection(model, data, 'left', [[0, 0, -2], [1, 1, -2]])
        np.testing.assert_allclose(xy, [[319.5, 179.5], [409.5, 89.5]])
        np.testing.assert_allclose(depth, [2, 2])
        self.assertEqual(calibration['width'], 640)

    def test_virtual_landmark_visibility(self):
        depth = np.full((360, 640), 2.)
        pixels = [[10, 10], [20, 20], [30, 30], [-1, 10], [0, 0]]
        self.assertEqual(keypoint_visibility(pixels, [1., 3., 2.002, 1., -1.], depth), [2, 1, 2, 0, 0])

    def test_seed_holdout_is_unconditional(self):
        self.assertTrue(all(parent_split('task', seed) == 'test' for seed in range(900000, 900200)))
        self.assertEqual(parent_split('task', 123), parent_split('task', 123))

    def test_fourteen_semantic_classes(self):
        self.assertEqual(len(CLASSES), 14)
        self.assertEqual(len(set(CLASSES)), 14)
        self.assertEqual(CLASSES[13], 'fixture')


if __name__ == '__main__':
    unittest.main()
