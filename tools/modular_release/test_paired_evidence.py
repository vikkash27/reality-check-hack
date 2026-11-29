import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import paired_evidence as paired
from . import sensor_evidence as sensor


class PairedEvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pack_revision = "a" * 40
        self.motion = self.write("motion.py", {})
        held = [f"synthetic-{i}" for i in range(20)]
        self.manifest = self.write(
            "manifest.json", {"tasks": [{"task_id": task, "v1_split": "held_out"} for task in held]}
        )
        cases = []
        groups = [("public", task, "public") for task, _ in sorted(sensor.PUBLIC)]
        groups.extend(("authored_held_out", task, "eval") for task in held)
        for i, (panel, task, profile) in enumerate(groups):
            for repeat in range(3):
                cases.append(
                    {
                        "case_group": f"group-{i}",
                        "case_id": f"{i}-{repeat}",
                        "seed": 900000 + (i % 4) + (repeat * 100) if panel == "public" else i * 3 + repeat,
                        "task": task,
                        "profile": profile,
                        "panel": panel,
                        "repeat": repeat,
                    }
                )
        self.bank = {
            "schema": "modular-fixed-paired-benchmark-v1",
            "arm_case_count": len(cases),
            "supersedes_unused_manifest_sha256": paired.SUPERSEDED_BANK_SHA256,
            "baseline_revision": paired.BASELINE,
            "baseline_hf_snapshot": paired.BASELINE_HF,
            "pack_published_from": self.pack_revision,
            "coverage_manifest_sha256": sensor.sha(self.manifest),
            "runner_motion_sha256": sensor.sha(self.motion),
            "safety": "enforce",
            "max_steps": 1200,
            "repeats_per_case_group": 3,
            "panel_weights": {"public": 0.25, "authored_held_out": 0.75},
            "cases": cases,
        }

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def check_bank(self):
        return paired.validate_bank(self.write("bank.json", self.bank), self.manifest, self.motion, self.pack_revision)

    def test_frozen_grid(self):
        self.assertEqual(self.check_bank()["arm_case_count"], 84)

    def test_superseded_preregistration_is_rejected(self):
        args = SimpleNamespace(paired_bank=self.root / "old-bank.json")
        with (
            patch.object(sensor, "sha", return_value=paired.SUPERSEDED_BANK_SHA256),
            self.assertRaisesRegex(ValueError, "preregistered digest"),
        ):
            paired.verify(args, None, None, None, None)

    def test_rejects_mixed_tray_variants(self):
        row = next(row for row in self.bank["cases"] if row["task"] == "bolt_to_tray" and row["repeat"] == 1)
        row["seed"] += 111
        with self.assertRaisesRegex(ValueError, "even-bolt or odd-washer"):
            self.check_bank()

    def test_rejects_replaced_public_anchor(self):
        row = next(row for row in self.bank["cases"] if row["panel"] == "public" and row["repeat"] == 0)
        row["seed"] += 12000
        with self.assertRaisesRegex(ValueError, "original public anchor"):
            self.check_bank()

    def test_rejects_duplicate_seed(self):
        self.bank["cases"][1]["seed"] = self.bank["cases"][0]["seed"]
        with self.assertRaisesRegex(ValueError, "Duplicate case"):
            self.check_bank()

    def test_rejects_wrong_baseline(self):
        self.bank["baseline_revision"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "reference"):
            self.check_bank()

    def test_rejects_incomplete_group(self):
        self.bank["cases"].pop()
        with self.assertRaisesRegex(ValueError, "three different seeds"):
            self.check_bank()

    def comparison(self):
        panel = {"protective_stops": 0, "success_over_attempted": {"numerator": 1}}
        bank = {"uncertainty": {"draws": 10000}, "arm_case_count": 84}
        result = {
            "schema": "modular-fixed-paired-benchmark-comparison-v1",
            "manifest_sha256": "bank",
            "strict_pairs": 84,
            "uncertainty": bank["uncertainty"],
            "paired_delta_interval": [-0.9, 1.2],
            "arms": {"candidate": {"panels": {"public": dict(panel), "authored_held_out": dict(panel)}}},
            "paired_score_delta": 0.3,
        }
        return result, bank

    def test_improvement_uncertainty_reserved_for_human(self):
        result, bank = self.comparison()
        paired.check_comparison(result, bank, "bank")

    def test_refuses_tied_or_regressed_score(self):
        for delta in (0.0, -1.0):
            result, bank = self.comparison()
            result["paired_score_delta"] = delta
            with self.assertRaisesRegex(ValueError, "improvement"):
                paired.check_comparison(result, bank, "bank")

    def test_requires_positive_held_out_and_zero_stops(self):
        result, bank = self.comparison()
        result["arms"]["candidate"]["panels"]["authored_held_out"]["success_over_attempted"] = {"numerator": 0}
        with self.assertRaisesRegex(ValueError, "safety gate"):
            paired.check_comparison(result, bank, "bank")
        result, bank = self.comparison()
        result["arms"]["candidate"]["panels"]["public"]["protective_stops"] = 1
        with self.assertRaisesRegex(ValueError, "safety gate"):
            paired.check_comparison(result, bank, "bank")

    def test_missing_pairs_or_uncertainty_fail(self):
        result, bank = self.comparison()
        result["strict_pairs"] = 83
        with self.assertRaisesRegex(ValueError, "Incomplete fixed paired comparison"):
            paired.check_comparison(result, bank, "bank")
        result, bank = self.comparison()
        result["paired_delta_interval"] = [float("nan"), 0.1]
        with self.assertRaisesRegex(ValueError, "uncertainty interval"):
            paired.check_comparison(result, bank, "bank")
