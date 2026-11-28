"""Regression checks against treating a smoke configuration as a real model."""
import json
from pathlib import Path
import tempfile
import unittest

from tools.model_check import require_model_config


class ModelGateTests(unittest.TestCase):
    def test_hold_cannot_pass_actual_model_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder)
            (weights / "policy_config.json").write_text(json.dumps({
                "config_version": 1, "backend": "hold", "chunk_size": 16,
            }))
            with self.assertRaisesRegex(ValueError, "hold verifies plumbing"):
                require_model_config(weights)

    def test_malformed_and_incomplete_configuration_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder)
            for value in [[], None, {}, {"backend": "flux"},
                          {"backend": "flux", "config_version": True, "chunk_size": 16}]:
                with self.subTest(value=value):
                    (weights / "policy_config.json").write_text(json.dumps(value))
                    with self.assertRaises(ValueError):
                        require_model_config(weights)

    def test_only_explicit_model_config_reaches_load_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder)
            config = {"config_version": 1, "backend": "flux", "chunk_size": 16}
            (weights / "policy_config.json").write_text(json.dumps(config))
            self.assertEqual(require_model_config(weights), config)
            # Passing this precondition is not proof that load() works.
            config["purpose"] = "contract_smoke_only_not_a_trained_policy"
            (weights / "policy_config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "smoke configuration"):
                require_model_config(weights)


if __name__ == "__main__":
    unittest.main()
