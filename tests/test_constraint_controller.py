"""Scope, paired-start and real closed-loop regressions for the constraint challenger."""

import importlib.util
import os
import unittest
from pathlib import Path

VISION = all(importlib.util.find_spec(m) for m in ("cv2", "numpy"))
from data_pipeline.sim.engine import DEFAULT_ENGINE_DIR

ENGINE = Path(
    os.environ.get("RC_ENGINE_DIR", DEFAULT_ENGINE_DIR)
)
NATIVE = (
    VISION and importlib.util.find_spec("mujoco") and (ENGINE / "rc_engine/embodiment.py").is_file()
)


@unittest.skipUnless(VISION, "requires NumPy and OpenCV")
class PerceptionTests(unittest.TestCase):
    def test_camera_ray_round_trip_at_multiple_resolutions(self):
        import numpy as np

        from evaluation.challengers.constraints.vision import intersect, pixel_at, ray, side_cameras

        point = np.array([0.58, -0.11, -0.148])
        for camera in side_cameras():
            for shape in ((360, 640), (180, 320)):
                uv = pixel_at(point, camera, shape)
                np.testing.assert_allclose(
                    intersect(ray(uv, camera, shape), point[-1]), point, atol=1e-4
                )

    def test_identical_views_cannot_imply_a_relocation(self):
        import numpy as np

        from evaluation.challengers.constraints.controller import ConstraintController

        rgb = np.full((90, 160, 3), (220, 25, 30), np.uint8)
        views = dict.fromkeys(("left", "right", "wrist"), rgb)
        obs = {
            "images": views,
            "goal": views,
            "instruction": "Move the red part.",
            "proprio": {
                "joint_pos": [0] * 6,
                "ee_pos": [0.5, 0.0, 0.4],
                "ee_quat": [0.0, 0.0, 1.0, 0.0],
            },
        }
        controller = ConstraintController()
        actions = controller.act(obs)
        self.assertEqual(controller.stage, "unresolved")
        np.testing.assert_array_equal(actions, [[0.0] * 6 + [1.0]] * 4)


@unittest.skipUnless(NATIVE, "requires practice engine, MuJoCo and OpenCV")
class NativeTests(unittest.TestCase):
    def test_training_stack_does_not_reuse_any_bank_parent(self):
        from data_pipeline.transfer_world import cases
        from evaluation.challengers.constraints.scenes import STACK_SEEDS, suite, training_stack

        self.assertTrue(set(STACK_SEEDS).isdisjoint(c.seed for c in cases()))
        self.assertTrue(all(c.split in {"training", "development"} for c in suite()))
        scene = training_stack(STACK_SEEDS[0])
        self.assertEqual([g.support for g in scene.goals], ["footprint", "foundation"])
        self.assertTrue(all(i.shape == "block" for i in scene.items))
        self.assertNotEqual(scene, training_stack(STACK_SEEDS[1]))

    def test_native_pair_requires_held_released_stack(self):
        from evaluation.challengers.constraints.benchmark import run
        from evaluation.challengers.constraints.scenes import suite

        case = next(c for c in suite() if c.seed == 851201)
        inactive, _ = run(case, "noop", ENGINE)
        active, _ = run(case, "constraints", ENGINE)
        self.assertEqual(inactive["observation_sha256"], active["observation_sha256"])
        self.assertFalse(inactive["score"]["success"])
        self.assertEqual(inactive["score"]["placed"], 1)
        self.assertTrue(active["score"]["success"])
        self.assertGreaterEqual(active["score"]["hold_steps"], 6)
        self.assertGreater(active["max_lift_with_pad_contact_m"], 0.080)
        self.assertTrue(all(p["released"] and p["support_contact"] for p in active["final"]))


if __name__ == "__main__":
    unittest.main()
