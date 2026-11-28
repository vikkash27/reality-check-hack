import math
import unittest
from importlib.util import find_spec

from data_pipeline.articulated_transfer.benchmark import CASES, SEEDS, run


@unittest.skipUnless(find_spec("mujoco"), "Requires the pinned practice engine")
class ArticulatedTransferTests(unittest.TestCase):
    def test_seeded_mechanisms_and_controls(self):
        for task, cases in CASES.items():
            for seed in SEEDS:
                forward = run(task, "forward", seed)
                for case in cases:
                    with self.subTest(task=task, seed=seed, case=case):
                        result = forward if case == "forward" else run(task, case, seed)
                        angle = result["fastener_relative_rad"]
                        self.assertEqual(result["complete"], case == "forward")
                        self.assertLess(result["max_engaged_pitch_error_m"], 1e-5)
                        if case == "wrong_direction":
                            self.assertLess(angle, -2 * math.pi)
                            expected_sign = 1 if task == "nut" else -1
                            self.assertGreater(expected_sign * result["axial_at_turn_end_m"], 0)
                        if case in ("slip", "unbraced"):
                            self.assertGreater(angle, 0)
                            self.assertLess(angle, 1)
                        if case == "unbraced":
                            self.assertGreater(result["base_rad"], 2 * math.pi)
                        if task == "lid":
                            self.assertEqual(result["release_step"] is not None, case == "forward")
                            if case == "forward":
                                self.assertGreater(result["axial_pull_m"], 0.015)
                            else:
                                self.assertLess(abs(result["axial_pull_m"]), 0.001)
                        if case == "release_disabled":
                            self.assertAlmostEqual(angle, forward["fastener_relative_rad"], places=3)


if __name__ == "__main__":
    unittest.main()
