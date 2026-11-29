"""CPU checks of the deployment adapter's numerical boundaries and registration."""

import unittest

import cv2
import numpy as np

from .perception import (
    CLASSES,
    decode_pose,
    decode_segment,
    intrinsics,
    pixel_to_fixture,
    preprocess,
    register_fixture,
)


class PerceptionContract(unittest.TestCase):
    def test_letterbox_rgb_alignment(self):
        bgr = np.zeros((360, 640, 3), np.uint8)
        bgr[:] = [1, 20, 255]
        x = preprocess(bgr)
        self.assertEqual(x.shape, (1, 3, 640, 640))
        np.testing.assert_allclose(x[0, :, 140, 0], [1.0, 20 / 255, 1 / 255])
        np.testing.assert_allclose(x[0, :, 139, 0], [114 / 255] * 3)
        with self.assertRaises(ValueError):
            preprocess(bgr.astype(float))

    def test_segmentation_shape_class_and_crop(self):
        pred = np.zeros((1, 4 + len(CLASSES) + 2, 1), np.float32)
        pred[0, :4, 0] = [320, 320, 100, 80]
        pred[0, 4 + 12, 0] = 0.9
        pred[0, -2:, 0] = [1, 0]
        proto = np.ones((1, 2, 160, 160), np.float32)
        result = decode_segment([pred, proto])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["class_name"], "washer_m33")
        self.assertEqual(result[0]["mask"].shape, (360, 640))
        self.assertTrue(result[0]["mask"][180, 320])
        self.assertFalse(result[0]["mask"][0, 0])
        np.testing.assert_array_equal(result[0]["box_xyxy"], [270, 140, 370, 220])

    def test_pose_coordinate_unpadding(self):
        pred = np.zeros((1, 47, 1), np.float32)
        pred[0, :5, 0] = [320, 320, 100, 100, 0.9]
        pred[0, 5:, 0] = np.tile([320, 200, 0.8], 14)
        result = decode_pose([pred])
        np.testing.assert_allclose(result[0], [320, 60, 0.8])

    def test_fixture_registration_and_ray_roundtrip(self):
        anchors = np.array(
            [
                [-0.1, -0.1, 0.115],
                [0.1, -0.1, 0.115],
                [0.1, 0.1, 0.115],
                [-0.1, 0.1, 0.115],
                [-0.02, 0, 0.115],
                [0, 0, 0.115],
                [0.02, 0, 0.115],
                [-0.05, 0.04, 0.115],
                [0, 0.04, 0.115],
                [0.05, 0.04, 0.115],
                [-0.1, -0.1, 0.022],
                [-0.03, -0.1, 0.022],
                [-0.03, 0.1, 0.022],
                [-0.1, 0.1, 0.022],
            ]
        )
        rvec = np.array([0.2, -0.12, 0.05])
        translation = np.array([0.01, 0.02, 0.85])
        focal = 305.0
        pixels, _ = cv2.projectPoints(
            anchors, rvec, translation, intrinsics(focal), None
        )
        keypoints = np.column_stack([pixels[:, 0], np.ones(14)])
        recovered = register_fixture(keypoints, anchors, focal)
        self.assertIsNotNone(recovered)
        self.assertLess(recovered["reprojection_rmse_px"], 1e-4)
        np.testing.assert_allclose(recovered["translation"], translation, atol=1e-5)
        point = pixel_to_fixture(pixels[4, 0], recovered, 0.115)
        np.testing.assert_allclose(point, anchors[4], atol=1e-5)
        keypoints[:9, 2] = 0
        self.assertIsNone(register_fixture(keypoints, anchors, focal))

    def test_nonfinite_or_wrong_model_shape_rejected(self):
        with self.assertRaises(ValueError):
            decode_pose([np.zeros((1, 46, 1))])
        bad = np.zeros((1, 47, 1))
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode_pose([bad])


if __name__ == "__main__":
    unittest.main()
