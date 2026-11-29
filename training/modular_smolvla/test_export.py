"""Focused guards for producing a ready SmolVLA release."""

import json
from pathlib import Path
import tempfile
import unittest

from training.modular_smolvla.export import complete_runtime_report, completed_checkpoint, publish_staged_release


class ExportGuardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name)
        self.receipt = self.run / "receipt.json"
        self.marker = self.run / "committed-checkpoints" / "00000005.json"
        self.checkpoint = self.run / "output/checkpoints/000005"
        self.marker.parent.mkdir()
        self.checkpoint.mkdir(parents=True)
        self.receipt_metadata = {
            "state": "completed", "exit_code": 0, "mode": "training", "train_manifest_sha256": "train",
            "function_call": "fc-test", "gpus": ["NVIDIA H100"], "last_committed_optimizer_step": 5,
        }
        self.marker_metadata = {"checkpoint": "000005", "optimizer_step": 5,
                                "training_metadata": {"step": 5}, "files": {"model.safetensors": 1}}

    def ready(self):
        self.receipt.write_text(json.dumps(self.receipt_metadata))
        self.marker.write_text(json.dumps(self.marker_metadata))

    def select(self):
        return completed_checkpoint(self.run, 5, "train", False)

    def test_missing_empty_and_whitespace_receipts_skip(self):
        self.assertIsNone(self.select())
        for contents in ("", " \n", "{"):
            with self.subTest(contents=contents):
                self.receipt.write_text(contents)
                self.assertIsNone(self.select())

    def test_failed_running_multi_gpu_and_wrong_manifest_skip(self):
        self.ready()
        for replacement in (
            {"state": "failed", "exit_code": 1}, {"state": "running"}, {"exit_code": False},
            {"gpus": ["H100", "H100"]}, {"train_manifest_sha256": "unrelated"},
        ):
            with self.subTest(replacement=replacement):
                self.receipt.write_text(json.dumps({**self.receipt_metadata, **replacement}))
                self.assertIsNone(self.select())

    def test_only_valid_numbered_committed_checkpoint_is_selected(self):
        self.ready()
        self.assertEqual(self.select()[2], self.checkpoint)
        self.marker.write_text("{}")
        self.assertIsNone(self.select())
        self.marker.write_text(json.dumps({"checkpoint": "../000005", "optimizer_step": 5}))
        self.assertIsNone(self.select())

    def test_runtime_requires_complete_matching_report(self):
        report_path = self.run / "offline-runtime.json"
        report = {
            "mode": "non_promotable_offline_checkpoint_smoke", "model_export_sha256": "model",
            "chunk_actions": 16, "repeat_identical": True, "device": "cpu", "peak_rss_kib": 123,
            "load_seconds": 2.1, "first_act_seconds": 0.9, "next_act_seconds_includes_memo_check": 1.01,
        }
        self.assertIsNone(complete_runtime_report(report_path, "model"))
        for contents in ("", " \n", json.dumps({"chunk_actions": 16})):
            report_path.write_text(contents)
            self.assertIsNone(complete_runtime_report(report_path, "model"))
        report_path.write_text(json.dumps(report))
        self.assertEqual(complete_runtime_report(report_path, "model"), report)
        self.assertIsNone(complete_runtime_report(report_path, "unrelated"))

    def test_publish_preserves_existing_ready_and_weights(self):
        stage = self.run / "stage"
        stages_weights = stage / "weights"
        stages_weights.mkdir(parents=True)
        (stages_weights / "model.safetensors").write_bytes(b"new")
        destination = self.run / "existing"
        old_weights = destination / "weights"
        old_weights.mkdir(parents=True)
        (old_weights / "model.safetensors").write_bytes(b"old")
        (destination / "READY.json").write_text("old READY")
        self.assertFalse(publish_staged_release(stage, destination, {"state": "READY"}))
        self.assertEqual((destination / "READY.json").read_text(), "old READY")
        self.assertEqual((old_weights / "model.safetensors").read_bytes(), b"old")
        fresh = self.run / "fresh"
        self.assertTrue(publish_staged_release(stage, fresh, {"state": "READY"}))
        self.assertEqual(json.loads((fresh / "READY.json").read_text())["state"], "READY")
        self.assertEqual((fresh / "weights/model.safetensors").read_bytes(), b"new")
        self.assertFalse(stage.exists())

    def test_single_device_fallback_receipts_are_eligible(self):
        self.ready()
        for device in ("NVIDIA H100 80GB HBM3", "NVIDIA L4", "NVIDIA A10G", "NVIDIA A10"):
            with self.subTest(device=device):
                self.receipt.write_text(json.dumps({**self.receipt_metadata, "gpus": [device]}))
                self.assertEqual(self.select()[2], self.checkpoint)
        self.receipt.write_text(json.dumps({**self.receipt_metadata, "gpus": ["Tesla T4"]}))
        self.assertIsNone(self.select())
