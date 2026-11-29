import json
import tempfile
import unittest
from pathlib import Path

from . import gate
from . import sensor_evidence as evidence


class SensorGateTest(unittest.TestCase):
    def put(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.digest = "a" * 64
        self.files = {"manifest.json": self.digest}
        self.weights = {"calibration.npz": self.digest}
        self.receipt = self.put(
            "receipt.json",
            {
                "schema": "modular-optical-candidate-v1",
                "observation_only": True,
                "mode": "optical",
                "challenger_revision": "b" * 40,
                "support_source_revision": "753637115dd28c9a50d810723d1a7d83cf37e991",
                "files": {"participant/manifest.json": self.digest, "weights/calibration.npz": self.digest},
            },
        )
        self.entry = {"entry_point": "modular_scripted.optical_policy:OpticalGenericPolicy"}
        tasks = [f"synthetic-{i}" for i in range(20)]
        self.manifest = self.put(
            "manifest.json", {"tasks": [{"task_id": task, "v1_split": "held_out"} for task in tasks]}
        )
        self.motion = self.put("motion.py", {})
        harness_files = {name: evidence.sha(self.put(name, {})) for name in ("coverage.py", "sensor_release_gate.py")}
        cases = [("public", task, seed, "public") for task, seed in sorted(evidence.PUBLIC)]
        cases.extend(("held_out", task, 102, "eval") for task in tasks)
        bank = {
            "schema": "modular-sensor-release-gate-v1",
            "coverage_manifest_sha256": evidence.sha(self.manifest),
            "runner_motion_sha256": evidence.sha(self.motion),
            "mode": evidence.SENSOR_MODE,
            "held_out_only_seed": 102,
            "earlier_confirmation_seeds": [101],
            "max_steps": 1200,
            "cases": [dict(zip(("panel", "task", "seed", "profile"), case)) for case in cases],
        }
        self.bank = self.put("bank.json", bank)
        source = {
            "revision": "b" * 40,
            "source_sha256": self.files,
            "weights_sha256": self.weights,
            "receipt_sha256": evidence.sha(self.receipt),
            "sensor": "optical_rgb_only",
        }
        self.pin = self.put(
            "pin.json",
            {
                "schema": "modular-sensor-candidate-pin-v1",
                "candidate": "test",
                "source": source,
                "release_bank_sha256": evidence.sha(self.bank),
            },
        )
        self.run = self.put(
            "run.json",
            {
                "stage": "held-out",
                "candidate": "test",
                "source": source,
                "candidate_pin_sha256": evidence.sha(self.pin),
                "cases": cases,
                "mode": evidence.SENSOR_MODE,
                "release_bank_sha256": evidence.sha(self.bank),
                "max_steps": 1200,
                "safety": "enforce",
                "harness_sha256": harness_files,
            },
        )
        self.summary = self.put(
            "summary.json",
            {
                "stage": "held-out",
                "complete": 28,
                "release_bank_cases": 28,
                "public_admission": True,
                "passed": True,
                "panels": {
                    panel: {"protective_stops": 0, "success_over_attempted": {"numerator": n, "denominator": size}}
                    for panel, n, size in (("held_out", 4, 20), ("public", 6, 8))
                },
            },
        )
        self.rows = []
        for i, (panel, task, seed, profile) in enumerate(cases):
            success = i < 6 or 8 <= i < 12
            self.rows.append(
                self.put(
                    f"{panel}-{task}-{seed}.json",
                    {
                        "panel": panel,
                        "task": task,
                        "seed": seed,
                        "profile": profile,
                        "steps": 12 if success else 1200,
                        "success": success,
                        "score": 70.0 if success else 7.5,
                        "precision": 0.0 if success else None,
                        "status": "success" if success else "failed",
                        "end_reason": "done" if success else "step_limit",
                        "failure_code": None,
                        "protective_stop": None,
                        "initial_state_sha256": self.digest,
                        "reset_view_sha256": {key: self.digest for key in evidence.VIEWS},
                    },
                )
            )

    def check(self):
        return evidence.validate(
            self.root,
            self.bank,
            self.pin,
            self.root,
            self.manifest,
            self.motion,
            self.receipt,
            self.files,
            self.weights,
            "optical",
        )

    def mutate(self, file, **fields):
        self.put(file.name, dict(evidence.read(file), **fields))

    def test_official_public_seeds_and_stops(self):
        self.assertEqual({seed for _, seed in gate.PUBLIC}, set(range(4)))
        self.assertEqual({seed for _, seed in evidence.PUBLIC}, set(range(900000, 900004)))
        rows = [
            {
                "task": task,
                "seed": seed,
                "success": i < 6,
                "act": {"total_s": 3},
                "failure_code": None,
                "end_reason": "done" if i < 6 else "step_limit",
            }
            for i, (task, seed) in enumerate(sorted(gate.PUBLIC))
        ]
        self.assertEqual(gate.public_successes(rows), 6)
        rows[-1]["end_reason"] = "protective_stop"
        with self.assertRaisesRegex(ValueError, "protective stop"):
            gate.public_successes(rows)

    def test_legacy_source_only_trained_verification(self):
        self.assertEqual(
            gate.check_capsule({"participant_sha256": self.files}, {}, self.files, self.weights), "trained"
        )

    def test_exact_optical_at_boundary(self):
        self.assertEqual(
            gate.check_capsule(evidence.read(self.receipt), self.entry, self.files, self.weights), "optical"
        )
        self.assertEqual(self.check()["successes"], {"held_out": 4, "public": 6})

    def test_estimator_keeps_partial_scores_and_group_weights(self):
        result = self.check()["score_estimate"]
        self.assertEqual(result["held_out_proxy_mean"], (4 * 70 + 16 * 7.5) / 20)
        self.assertEqual(sorted(result["public_task_means"].values()), [38.75, 70.0])
        self.assertEqual(result["estimated_points"], 28.59375)
        self.assertEqual(result["leaderboard_precision_points"], 28.59)
        self.assertTrue(result["beats_best"])

    def test_estimate_must_beat_published_precision(self):
        public = {task: [80.0, 80.0, 80.0, 0.0] for task, _ in evidence.PUBLIC}
        # Public group contributes 15 points. Choose proxy means around the displayed tie.
        for points, passed in ((17.03, False), (17.034999, False), (17.035, True)):
            held = {str(i): [(points - 15) / 0.75] for i in range(20)}
            self.assertEqual(evidence.estimate_points(public, held)["beats_best"], passed)

    def test_refuses_unscored_episodes_and_normalized_scores(self):
        for raw in (None, True, float("nan"), float("inf"), -1, 0.9):
            with self.subTest(raw=raw):
                self.mutate(self.rows[0], score=raw)
                with self.assertRaises(ValueError):
                    self.check()
        self.mutate(self.rows[0], score=70.0)
        self.mutate(self.rows[-1], score=None)
        with self.assertRaisesRegex(ValueError, "episode points"):
            self.check()

    def test_allows_completed_points_over_100(self):
        self.mutate(self.rows[0], steps=75, precision=1.0, score=115.0)
        self.assertTrue(self.check()["score_estimate"]["beats_best"])

    def test_refuses_other_source_and_weights(self):
        self.weights["extra"] = self.digest
        with self.assertRaisesRegex(ValueError, "source or weights"):
            gate.check_capsule(evidence.read(self.receipt), self.entry, self.files, self.weights)
        with self.assertRaisesRegex(ValueError, "source or weights"):
            self.check()

    def test_refuses_mislabelled_provider(self):
        self.entry["entry_point"] = "other:Policy"
        with self.assertRaisesRegex(ValueError, "provider"):
            gate.check_capsule(evidence.read(self.receipt), self.entry, self.files, self.weights)

    def test_rejects_three_held_out_successes(self):
        self.mutate(self.rows[8], success=False, status="failed", end_reason="step_limit", score=7.5)
        with self.assertRaisesRegex(ValueError, "Sensor gate failed"):
            self.check()

    def test_rejects_five_public_successes(self):
        self.mutate(self.rows[0], success=False, status="failed", end_reason="step_limit", score=7.5)
        with self.assertRaisesRegex(ValueError, "Sensor gate failed"):
            self.check()

    def test_stop_rejected_even_if_summary_passes(self):
        self.mutate(self.rows[-1], protective_stop={"limit": "j1"})
        with self.assertRaisesRegex(ValueError, "stopped"):
            self.check()

    def test_requires_completed_rows_and_bank(self):
        self.rows[-1].unlink()
        with self.assertRaises(FileNotFoundError):
            self.check()
        self.mutate(self.run, stage="public")
        with self.assertRaisesRegex(ValueError, "Incomplete sensor evidence"):
            self.check()

    def test_rejects_mismatched_candidate_pin(self):
        self.mutate(self.pin, candidate="different")
        with self.assertRaisesRegex(ValueError, "candidate pin mismatch"):
            self.check()

    def test_rejects_untrusted_mode(self):
        self.mutate(self.run, mode="oracle")
        with self.assertRaisesRegex(ValueError, "observation mode"):
            self.check()

    def test_rejects_reused_confirmation_seed(self):
        self.mutate(self.bank, earlier_confirmation_seeds=[102])
        self.mutate(self.run, release_bank_sha256=evidence.sha(self.bank))
        with self.assertRaisesRegex(ValueError, "Reused confirmation seed"):
            self.check()
