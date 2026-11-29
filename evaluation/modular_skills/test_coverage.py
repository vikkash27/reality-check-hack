"""Regression checks for evaluator observation and denominator boundaries."""
import unittest

from .coverage import PROPRIO, ROLES, case_row, policy_packet, summarize
from .coverage_compare import match_status


class TestCoverage(unittest.TestCase):
    def test_packet_drops_private_data_inside_camera_and_proprio_maps(self):
        wire = {
            "schema_version": 3, "step": 0, "instruction": "Move the part.",
            "task_id": "official_public_id", "seed": 900000, "truth": "no",
            "images": dict.fromkeys((*ROLES, "overhead"), "jpeg"),
            "goal": dict.fromkeys((*ROLES, "overhead"), "jpeg"),
            "proprio": dict.fromkeys((*PROPRIO, "commanded_target"), 0.0),
        }
        packet = policy_packet(wire)
        self.assertEqual(set(packet), {"schema_version", "step", "instruction", "episode_id", "images", "goal", "proprio"})
        self.assertEqual(tuple(packet["images"]), ROLES)
        self.assertEqual(tuple(packet["goal"]), ROLES)
        self.assertEqual(tuple(packet["proprio"]), PROPRIO)
        self.assertEqual(policy_packet(wire, public=True)["task_id"], "official_public_id")

    def test_unsupported_and_error_do_not_shrink_attempted_denominators(self):
        success, failure, unsupported, error = [case_row("a", i, "eval") for i in range(4)]
        success.update(status="success", success=True, supported=True, steps=300, precision=0.91)
        failure.update(status="failed", supported=True, steps=200)
        unsupported.update(status="unsupported", supported=False, steps=0)
        result = summarize([success, failure, unsupported, error])
        self.assertEqual(result["success_over_attempted"], {"numerator": 1, "denominator": 4})
        self.assertEqual(result["success_over_supported"], {"numerator": 1, "denominator": 2})
        self.assertEqual(result["precision_over_successes"], {"n": 1, "mean": 0.91})
        self.assertEqual(result["steps_over_applied_rollouts"], {"n": 2, "mean": 250.0})
        self.assertEqual(result["status_counts"], dict(success=1, failed=1, unsupported=1, runtime_error=1))

    def test_pair_rejects_missing_or_different_reset_image_evidence(self):
        row = dict(initial_state_sha256="physics", room="workshop", instruction="Move it.", target_parts=["bolt"])
        self.assertEqual(match_status(row, row, False), ([], []))
        self.assertEqual(match_status(row, row, True), (["reset_view_sha256"], []))
        first = dict(row, reset_view_sha256={"images.left": "a"})
        second = dict(row, reset_view_sha256={"images.left": "b"})
        self.assertEqual(match_status(first, second, True), ([], ["reset_view_sha256"]))


if __name__ == "__main__":
    unittest.main()
