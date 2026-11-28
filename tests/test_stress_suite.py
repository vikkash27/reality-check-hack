"""Coverage and scoring regressions for the public diagnostic suites."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from evaluation import stress_suite as stress


def report_for(cases, *, success=False, score=0.0):
    rows = [{"task": case["task_id"], "seed": case["seed"], "success": success, "score": score,
             "steps": 150, "end_reason": None, "failure_code": None,
             "clamps": {}, "held": {}, "act": {"total_s": 0.3}}
            for case in cases]
    points = score if score is not None else 0.0
    breakdown = {case["task_id"]: points for case in cases}
    return {"scorer": "engine-v2", "total": points, "breakdown": breakdown,
            "episodes": rows, "act_budget_s": 90.0}


class StressSuiteTests(unittest.TestCase):
    def test_pinned_public_cases_are_disjoint_and_cover_hard_poses_and_rooms(self):
        suite = stress.load_suite()
        config = json.loads((stress.ROOT / "configs/evaluation.json").read_text())
        reserved = {seed for name in ("quick", "promotion", "final_untouched") for seed in config[name]["seeds"]}
        self.assertTrue(reserved.isdisjoint(case["seed"] for case in suite["cases"]))
        self.assertEqual(len(stress.groups_for(suite["cases"])), 8)
        tray = [case for case in suite["cases"] if case["task_id"] == "bolt_to_tray"]
        self.assertEqual(sum(case["poses"].get("bolt") == "leaning" for case in tray), 8)
        self.assertEqual(sum(case["poses"].get("bolt") == "standing" for case in tray), 8)
        self.assertEqual(sum("washer" in case["poses"] for case in tray), 16)
        fixture = [case for case in suite["cases"] if case["task_id"] == "bolt_and_nut_to_fixture"]
        self.assertTrue(all(case["poses"]["small_bolt"] == "leaning" or case["poses"]["nut"] == "on_edge"
                            for case in fixture))

    def test_screen_is_four_predeclared_cases_with_its_own_identity(self):
        suite = stress.load_suite(screen=True)
        self.assertEqual(suite["id"], "pressure_screen")
        self.assertEqual(suite["case_count"], 4)
        self.assertEqual({case["seed"] for case in suite["cases"]}, {2060, 2005})
        self.assertNotEqual(stress.suite_digest(suite), stress.suite_digest(stress.load_suite()))

    def test_duplicate_or_unsupported_cases_are_rejected(self):
        suite = stress.load_suite()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            suite["cases"][1] = suite["cases"][0]
            path.write_text(json.dumps(suite))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                stress.load_suite(path)

    def test_official_score_above_100_is_preserved(self):
        cases = stress.load_suite(screen=True)["cases"]
        rows = stress.checked_rows(report_for(cases, success=True, score=105.0), cases)
        self.assertEqual(rows[0]["diagnostic_points"], 105.0)
        summary = stress.summarize(stress.load_suite(screen=True), rows, status="complete")
        self.assertEqual(summary["total"], 105.0)
        self.assertTrue(summary["strict_suite_pass"])

    def test_scored_policy_failure_counts_as_zero_with_zero_steps_allowed(self):
        cases = stress.load_suite(screen=True)["cases"]
        report = report_for(cases, score=None)
        for row in report["episodes"]:
            row.update(failure_code="policy_timeout", steps=0)
        rows = stress.checked_rows(report, cases)
        self.assertTrue(all(row["score"] is None and row["diagnostic_points"] == 0 for row in rows))
        self.assertFalse(any(row["strict_pass"] for row in rows))

    def test_infrastructure_failure_and_forged_totals_are_rejected(self):
        cases = stress.load_suite(screen=True)["cases"]
        report = report_for(cases)
        report["episodes"][0]["failure_code"] = "infra_error"
        with self.assertRaisesRegex(ValueError, "unscored failure"):
            stress.checked_rows(report, cases)
        report = report_for(cases)
        report["total"] = 12
        with self.assertRaisesRegex(ValueError, "total disagrees"):
            stress.checked_rows(report, cases)

    def test_operational_gates_preserve_raw_score(self):
        cases = stress.load_suite(screen=True)["cases"]
        report = report_for(cases, success=True, score=105)
        report["episodes"][0]["clamps"] = {"joint_step": {"2": 1}}
        report["episodes"][1]["held"] = {"malformed": 1}
        report["episodes"][2]["act"]["total_s"] = 60.001
        rows = stress.checked_rows(report, cases)
        self.assertEqual([row["strict_pass"] for row in rows], [False, False, False, True])
        self.assertEqual([row["score"] for row in rows], [105] * 4)

    def test_incomplete_and_capped_runs_cannot_pass_full_suite(self):
        suite = stress.load_suite(screen=True)
        rows = stress.checked_rows(report_for(suite["cases"], success=True, score=105), suite["cases"])
        self.assertFalse(stress.summarize(suite, rows[:1], status="complete")["full_suite"])
        self.assertFalse(stress.summarize(suite, rows, status="complete", modified=True)["full_suite"])
        with self.assertRaisesRegex(ValueError, "complete, uncapped"):
            stress.compare_summaries(stress.summarize(suite, rows, status="complete", modified=True), {})

    def test_pairing_rejects_screen_and_full_bank_mix(self):
        screen = stress.load_suite(screen=True)
        rows = stress.checked_rows(report_for(screen["cases"]), screen["cases"])
        before = stress.summarize(screen, rows, status="complete")
        after = deepcopy(before)
        after["suite_sha256"] = stress.suite_digest(stress.load_suite())
        with self.assertRaisesRegex(ValueError, "suite revisions differ"):
            stress.compare_summaries(before, after)

    def test_release_command_preserves_explicit_source_and_weights(self):
        cases = stress.load_suite(screen=True)["cases"][:1]
        args = argparse.Namespace(candidate="release", policy_repo="/release", policy_subdir="controller",
                                  engine="http://127.0.0.1:18092", revision="a" * 40, max_steps=None)
        command = stress.command_for(args, cases, Path("/weights"))
        self.assertIn("/release", command)
        self.assertIn("controller", command)
        self.assertIn("/weights", command)
        self.assertNotIn("--max-steps", command)


if __name__ == "__main__":
    unittest.main()
