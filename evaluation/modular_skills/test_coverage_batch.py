"""Regression coverage for split and cross-runtime resume rules."""
import json
import tempfile
from pathlib import Path
import unittest

from evaluation.modular_skills.coverage import ROOT, case_row
from evaluation.modular_skills.coverage_batch import (
    LEGACY_HARNESS, case_bank, case_path, completeness, import_committed_run, import_rows, paired, save, select, summarize_directory,
    trained_release, verify_resume,
)
from evaluation.modular_skills.coverage_policy import read_phase_trace


class CoverageBatchTests(unittest.TestCase):
    def test_case_bank_and_priority(self):
        cases, splits = case_bank(ROOT / "configs/modular_coverage")
        self.assertEqual(len(set(cases)), 576)
        self.assertEqual(len(select(cases, splits, "held-out")), 168)
        priority = select(cases, splits, "priority")
        self.assertEqual(sum(case[0] == "coverage" for case in priority), 20)
        self.assertEqual(sum(case[0] == "public" for case in priority), 8)

    def test_resume_rejects_different_fingerprint(self):
        cases, splits = case_bank(ROOT / "configs/modular_coverage")
        row = case_row("bolt_to_tray", 900000, "public")
        row.update(status="failed", end_reason="step_limit", steps=1200)
        spec = dict(cases=cases, splits=splits, harness_sha256={"new": "source"},
                    controller={"fingerprint": "candidate-a"}, manifest_sha256="manifest",
                    coverage_pack_sha256={}, engine_identity={"mujoco": "4.0.1"})
        legacy = dict(spec, protocol="modular-coverage-physics-v1", harness_sha256=LEGACY_HARNESS,
                      runtime={"mujoco": "4.0.1", "platform": "macOS"},
                      case_config={"panel": "public", "profile": "public", "max_steps": 1200,
                                   "safety": "enforce", "tasks": [row["task"]], "seeds": [row["seed"]]})
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save(directory / "run.json", legacy)
            (directory / "episodes.jsonl").write_text(json.dumps(row) + "\n")
            self.assertEqual(len(import_rows(spec, [directory])), 1)
            self.assertEqual(len(import_rows(spec, [directory, directory])), 1)
            with self.assertRaisesRegex(ValueError, "mismatch in controller"):
                import_rows(dict(spec, controller={"fingerprint": "candidate-b"}), [directory])

    def test_completeness_distinguishes_pending_cases_from_exhausted_retries(self):
        cases = [("coverage", "test", seed) for seed in range(900000, 900004)]
        recorded = {cases[0]: {}}
        finished = {"completed": 1, "infrastructure_errors": [{"case": cases[1]}]}
        queued = {"queued_cases": [cases[2]]}
        result = completeness(cases, recorded, [finished, queued])
        self.assertEqual(result, {"planned": 4, "committed": 1, "missing": 3, "missing_pending": 1,
                                  "missing_after_infrastructure_failure": 1, "other_missing_or_not_queued": 1})
        queued["queued_cases"].append(cases[1])
        self.assertEqual(completeness(cases, recorded, [finished, queued])["missing_pending"], 2)

    def test_retry_metadata_does_not_change_run_identity(self):
        spec = {"launcher_sha256": {"launcher": "original"}, "harness_sha256": {"physics": "pinned"},
                "cases": [("public", "first", 900000), ("coverage", "second", 900001)]}
        verify_resume(spec, dict(spec, launcher_sha256={"launcher": "retry"}, cases=list(reversed(spec["cases"]))))
        with self.assertRaisesRegex(ValueError, "harness_sha256"):
            verify_resume(spec, dict(spec, harness_sha256={"physics": "changed"}))
        with self.assertRaisesRegex(ValueError, "different case bank"):
            verify_resume(spec, dict(spec, cases=spec["cases"][:1]))

    def test_cross_volume_resume_preserves_existing_case_and_runtime(self):
        spec = {"run_id": "frozen", "cases": [("public", "existing", 900000), ("public", "missing", 900001)],
                "engine_identity": {"mujoco": "4.0.1"}, "harness_sha256": {"physics": "exact"}}
        case = tuple(spec["cases"][0])
        row = case_row(case[1], case[2], "public")
        row.update(status="failed", end_reason="step_limit", steps=1200)
        record = {"row": row, "runtime": {"mujoco": "4.0.1", "platform": "Linux"}, "source": "modal"}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save(directory / "run.json", spec)
            save(case_path(directory, case), record)
            carried = import_committed_run(spec, directory)
            self.assertEqual(list(carried), [case])
            self.assertEqual(carried[case]["row"], row)
            self.assertEqual(carried[case]["runtime"], record["runtime"])
            self.assertIn("carried_over_run_sha256", carried[case])

    def test_trained_receipt_requires_exact_validation_above_both_thresholds(self):
        descriptor = {"production_eligible": True, "onnx_sha256": "onnx", "source_checkpoint_sha256": "pt",
                      "snapshot_sha256": "data"}
        controller = {"revision": "source", "files_sha256": {}, "weight_sha256": {
            "modular_perception.json": "manifest", "segment.onnx": "onnx", "pose.onnx": "onnx",
            "validation/segment.json": "a" * 64, "validation/pose.json": "a" * 64,
            "training/segment.json": "b" * 64, "training/pose.json": "b" * 64,
            "validation-certificate.json": "c" * 64,
        }}
        snapshots = {"segment": "data", "pose": "data"}
        validation = {
            kind: {"schema": "modular-perception-validation-v1", "status": "PASS",
                   "task": kind, "split": "val", "production_eligible": True,
                   "source_checkpoint_sha256": "pt", "training_snapshot_sha256": "data",
                   "validation_snapshot_sha256": "independent-val-data",
                   "receipt_file": f"validation/{kind}.json", "training_proof_file": f"training/{kind}.json",
                   "training_proof_sha256": "b" * 64,
                   "evaluated_images": 4, "certified_heldout_images": 4,
                   "metrics": {metric: score}, "receipt_sha256": "a" * 64}
            for kind, metric, score in (
                ("segment", "metrics/mAP50(M)", 0.71), ("pose", "metrics/mAP50(P)", 0.61),
            )
        }
        receipt = {"schema": "modular-trained-candidate-v1", "observation_only": True,
                   "snapshot_sha256": "data", "snapshot_sha256_by_kind": snapshots,
                   "challenger_revision": "source", "training": {"segment": descriptor, "pose": descriptor},
                   "validation": validation,
                   "validation_certificate": {"snapshot_sha256": "independent-val-data", "heldout_images": 4,
                                              "file": "validation-certificate.json", "sha256": "c" * 64},
                   "files": {f"weights/{path}": digest for path, digest in controller["weight_sha256"].items()}}
        manifest = {"schema": "modular-perception-onnx-v1", "production_eligible": True,
                    "snapshot_sha256": "data", "snapshot_sha256_by_kind": snapshots, "validation": validation,
                    "validation_certificate": receipt["validation_certificate"],
                    **{kind: {"file": f"{kind}.onnx", "sha256": "onnx", "source_checkpoint_sha256": "pt",
                              "snapshot_sha256": "data"}
                       for kind in ("segment", "pose")}}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            receipt_path = directory / "receipt.json"
            manifest_path = directory / "modular_perception.json"
            save(receipt_path, receipt)
            save(manifest_path, manifest)
            self.assertEqual(trained_release(receipt_path, controller, directory)["snapshot_sha256"], "data")
            receipt["validation_certificate"]["sha256"] = "d" * 64
            save(receipt_path, receipt)
            save(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, "Validation certificate is missing"):
                trained_release(receipt_path, controller, directory)
            receipt["validation_certificate"]["sha256"] = "c" * 64
            save(manifest_path, manifest)
            descriptor["production_eligible"] = False
            save(receipt_path, receipt)
            with self.assertRaisesRegex(ValueError, "certified frozen production checkpoint"):
                trained_release(receipt_path, controller, directory)
            descriptor["production_eligible"] = True
            validation["pose"]["metrics"]["metrics/mAP50(P)"] = 0.60
            save(receipt_path, receipt)
            save(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, r"pose.*strictly above 0.60"):
                trained_release(receipt_path, controller, directory)
            validation["pose"]["metrics"]["metrics/mAP50(P)"] = 0.65
            validation["pose"]["source_checkpoint_sha256"] = "wrong-checkpoint"
            save(receipt_path, receipt)
            save(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, r"pose.*strictly above 0.60"):
                trained_release(receipt_path, controller, directory)

    def test_parses_policy_watchdog_separately_from_physics_end(self):
        trace = read_phase_trace(
            'extra log\nRC_PHASE {"step":0,"phase":"observe"}\n'
            'RC_PHASE invalid\nRC_PHASE {"step":760,"phase":"observe","stop":"episode_watchdog"}\n'
            'RC_PHASE {"step":10,"phase":"out_of_order"}'
        )
        self.assertEqual([event["step"] for event in trace], [0, 760])
        self.assertEqual(trace[-1]["stop"], "episode_watchdog")

    def test_reports_partial_results_and_rejects_render_mismatches(self):
        cases, splits = case_bank(ROOT / "configs/modular_coverage")
        case = select(cases, splits, "priority")[8]
        row = case_row(case[1], case[2], "eval")
        row.update(status="failed", end_reason="protective_stop", failure_code=None,
                   steps=185, protective_stop={"limit": "tcp_force_n", "step": 185, "value": 155},
                   clamps={"joint": 3}, safety_peaks={"tcp_force_n": 155},
                   initial_state_sha256="state", room="office",
                   instruction="assemble", target_parts=["nut"], reset_view_sha256={"wrist": "view-a"})
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            save(directory / "run.json", dict(cases=cases, splits=splits))
            save(case_path(directory, case), {"row": row, "source": "modal", "runtime": {"platform": "Linux"}})
            _, records, results = summarize_directory(directory)
            self.assertEqual(results["held_out"]["attempted"], 1)
            self.assertEqual(results["held_out"]["scheduled_bank"], 160)
            self.assertEqual(results["priority_held_out"]["steps_over_applied_rollouts"], {"n": 1, "mean": 185})
            self.assertEqual(results["held_out"]["precision_over_successes"]["n"], 0)
            self.assertEqual(results["held_out"]["clamp_counts"], {"joint": 3})
            self.assertEqual(results["held_out"]["tcp_force_above_120n"], {"numerator": 1, "denominator": 1})
            self.assertEqual(results["held_out"]["protective_stop_reasons"], {"tcp_force_n": 1})
            candidate = {case: {"row": dict(row, reset_view_sha256={"wrist": "view-b"}), "group": "held_out"}}
            report = paired(records, candidate)["held_out"]
            self.assertEqual(report["matched_pairs"], 0)
            self.assertEqual(report["unmatched_fields"], {"reset_view_sha256": 1})


if __name__ == "__main__":
    unittest.main()
