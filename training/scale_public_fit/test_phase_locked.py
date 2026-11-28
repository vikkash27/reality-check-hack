"""Regression checks for target-history accounting and phase authority."""
import unittest
import numpy as np
from training.scale_public_fit.bounded import BoundedCorrection
from training.scale_public_fit.phase_locked import PhaseLockedCorrection


class PhaseLockedTests(unittest.TestCase):
    def setUp(self):
        self.base = np.tile([0.01, 0, 0, 0, 0, 0, 1.0], (6, 1))
        self.prediction = np.tile([0.02, 0, 0, 0, 0, 0, 1.0], (6, 1))
        self.proprio = dict(ee_pos=[0.5, 0, 0.1])

    def test_zero_matches_existing_bounded_zero(self):
        phase = PhaseLockedCorrection()
        prior = BoundedCorrection()
        for _ in range(8):
            expected = prior(self.base, self.prediction, "zero", 0.9)
            actual = phase(self.base, self.prediction, "zero", 0.9, "approach", self.proprio)
            np.testing.assert_allclose(actual, expected, atol=1e-15)
            self.assertFalse(phase.diagnostics["enabled"])

    def test_qualified_model_changes_applied_joint_commands(self):
        learned, zero = PhaseLockedCorrection(), PhaseLockedCorrection()
        actual = learned(self.base, self.prediction, "flux", 1, "approach", self.proprio)
        control = zero(self.base, self.prediction, "zero", 1, "approach", self.proprio)
        self.assertTrue(learned.diagnostics["enabled"])
        self.assertGreater(np.max(np.abs(actual[:, :6] - control[:, :6])), 0.001)
        np.testing.assert_array_equal(actual[:, 6], self.base[:, 6])

    def test_conflicting_grip_and_contact_phase_reject_learned_direction(self):
        for phase, grip in [("close", 1.0), ("approach", 0.0)]:
            controller = PhaseLockedCorrection()
            prediction = self.prediction.copy()
            prediction[:, 6] = grip
            actual = controller(self.base, prediction, "flux", 1, phase, self.proprio)
            expected = PhaseLockedCorrection()(self.base, prediction, "zero", 1, phase, self.proprio)
            np.testing.assert_array_equal(actual, expected)
            self.assertFalse(controller.diagnostics["enabled"])

    def test_target_offset_is_bounded_without_accumulating_drift(self):
        controller = PhaseLockedCorrection()
        total = np.zeros(6)
        for i in range(100):
            phase = "approach" if i < 50 else "close"
            actual = controller(self.base, self.prediction, "flux", 1, phase, self.proprio)
            total += (actual[:, :6] - self.base[:, :6]).sum(0)
            np.testing.assert_allclose(total, controller.offset, atol=1e-12)
            self.assertLessEqual(np.max(np.abs(total)), controller.TARGET_LIMIT + 1e-12)
            self.assertLessEqual(np.max(np.abs(actual[:, :6])), 0.05)


class PhaseParticipantTests(unittest.TestCase):
    def test_duplicate_request_preserves_controller_state_and_response(self):
        from threading import RLock
        from types import SimpleNamespace
        from training.scale_public_fit.phase_participant import PhaseLockedPolicy

        base = dict(type="joint_delta", values=[0.01, 0, 0, 0, 0, 0], gripper=1.0)
        student = SimpleNamespace(goal=None, predict=lambda packet: np.tile(
            [0.02, 0, 0, 0, 0, 0, 1.0], (6, 1)))
        policy = PhaseLockedPolicy()
        policy.executor = SimpleNamespace(act=lambda packet: base,
                                          diagnostics=lambda: dict(stage="approach"))
        policy.student, policy.episode = student, None
        policy.responses, policy.lock = {}, RLock()
        policy.controller = PhaseLockedCorrection()
        packet = dict(episode_id="one", step=0,
                      proprio=dict(gripper=1.0, ee_pos=[0.5, 0, 0.1]))
        first = policy.act(packet)
        offset = policy.controller.offset.copy()
        second = policy.act(packet)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(offset, policy.controller.offset)
        second["actions"][0]["values"][0] = 999
        self.assertEqual(first, policy.act(packet))
        self.assertEqual(first, policy.act(dict(packet, episode_id="two")))


if __name__ == "__main__":
    unittest.main()
