"""Regression checks for stricter native demonstration safety admission."""

import unittest
from types import SimpleNamespace

import numpy as np

from .nut import physical_rejection, safety_record


class SafetyAdmissionTest(unittest.TestCase):
    def record(self, peak, stop=None):
        limits = {"tcp_force_n": 150.0, "momentum_kg_m_s": 25.0, "power_w": 300.0}
        env = SimpleNamespace(
            safety_peaks=dict.fromkeys(limits, 1.0), protective_stop=stop
        )
        return safety_record([(env, np.asarray(peak), limits)])

    def test_force_spike_rejects_safe_control_step_mean(self):
        self.assertFalse(self.record([151.0, 2.0, 3.0])["passed"])

    def test_nonfinite_sample_is_rejected(self):
        self.assertFalse(self.record([float("nan"), 2.0, 3.0])["passed"])

    def test_enforced_stop_remains_disqualifying(self):
        self.assertFalse(self.record([1.0, 2.0, 3.0], {"limit": "workspace"})["passed"])

    def test_native_threshold_is_allowed(self):
        self.assertTrue(self.record([150.0, 25.0, 300.0])["passed"])


class NativePhysicalAdmissionTest(unittest.TestCase):
    def test_lift_without_bilateral_pad_contact_is_rejected(self):
        self.assertEqual(
            physical_rejection(
                {
                    "max_bilateral_lift_m": 0.0,
                    "max_non_target_displacement_m": {"decoy": 0.0},
                }
            ),
            "no_native_bilateral_pad_contact_at_25mm_lift",
        )

    def test_non_target_excursion_is_rejected(self):
        self.assertEqual(
            physical_rejection(
                {
                    "max_bilateral_lift_m": 0.10,
                    "max_non_target_displacement_m": {"decoy": 0.00401},
                }
            ),
            "non_target_moved_more_than_4mm",
        )

    def test_confirmed_lift_with_stationary_non_targets_is_eligible(self):
        self.assertIsNone(
            physical_rejection(
                {
                    "max_bilateral_lift_m": 0.025,
                    "max_non_target_displacement_m": {"decoy": 0.004},
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
