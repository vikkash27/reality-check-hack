import base64
import types
import unittest

import numpy as np

from training.public_washer_correction.controller import install
from training.public_washer_correction.head import ReleaseOffsetRidge, picker


class CorrectionTest(unittest.TestCase):
    def test_changed_wrist_map_reaches_returned_joint_increment(self):
        # The readout is trained in this unit fixture. The physical replay test uses the actual frozen VAE.
        x = np.stack([-np.ones(1440), np.ones(1440)])
        model = ReleaseOffsetRidge.fit(
            "flux", x, np.zeros((2, 3)), np.array([[-0.015, 0.0], [0.015, 0.0]])
        )

        def action(image):
            arm = types.SimpleNamespace(
                tray=np.array([0.6, 0.1]), stage="release", heading=0.0
            )
            arm.washer_step = lambda obs: (arm.tray - np.array([0.6, 0.1]))[
                0
            ]  # servo surrogate
            policy = types.SimpleNamespace(
                original=types.SimpleNamespace(
                    baseline=types.SimpleNamespace(
                        executor=types.SimpleNamespace(washer=arm)
                    )
                )
            )
            encode = lambda sample: np.full(
                (12, 20, 96), 1 if sample["jpeg"] == b"bright" else -1
            )
            install(policy, picker(model, "flux", encode))
            obs = dict(
                episode_id="same",
                images=dict(wrist=base64.b64encode(image)),
                proprio=dict(gripper=0.44),
            )
            first = arm.washer_step(obs)
            self.assertEqual(first, arm.washer_step(obs))
            return first

        self.assertLess(action(b"dark"), -0.01)
        self.assertGreater(action(b"bright"), 0.01)

    def test_invalid_native_map_fails(self):
        from training.public_washer_correction.head import visual

        with self.assertRaises(ValueError):
            visual("flux", {}, lambda _: np.full((12, 20, 96), np.nan))
