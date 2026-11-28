"""Portable regressions use actual rc_runner.practice stdout from the native starter smoke."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from evaluation import compare as ev
from evaluation import run_bank

SMOKE = Path(__file__).parent / "fixtures/native_practice_smoke.json"
CONFIG, _ = ev.read_object(ev.ROOT / "configs/evaluation.json")
PACK, _ = ev.read_object(ev.ROOT / "configs/participant_pack.json")
RELEASE, RELEASE_HASH = ev.read_object(ev.ROOT / "docs/competition/runtime/release.json")
DIGEST = "sha256:" + "a" * 64


class PairedResultsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.baseline, self.candidate = (Path(tmp.name) / name for name in ("baseline", "candidate"))
        smoke, _ = ev.read_object(SMOKE)
        # Extend the two real seed-0 rows for coverage tests only.
        self.report = {**smoke, "episodes": [
            dict(row, seed=seed) for row in smoke["episodes"] for seed in CONFIG["quick"]["seeds"]]}
        self.context = {
            "execution_mode": "native", "runtime_revision": DIGEST, "git_sha": "a" * 40,
            "weights_manifest_sha256": DIGEST, "bank": "quick", "platform": "darwin/arm64",
            "hardware": "unit-test CPU", "engine_revision": PACK["published_from"],
            "pack_revision": PACK["published_from"], "release_sha256": RELEASE_HASH,
            "settings": {"judged": True, "scenario_seconds": 60, "max_steps": 16, "warmup_acts": 3,
                         "camera_configuration": "three_view", "safety_stop": "measure",
                         "room": None, "act_timeout": 10},
        }
        self.save(self.baseline, self.report, self.context)

    def save(self, directory, report, context):
        directory.mkdir(exist_ok=True)
        raw = json.dumps(report).encode()
        (directory / "report.json").write_bytes(raw)
        context = {**context, "report_sha256": hashlib.sha256(raw).hexdigest()}
        (directory / "context.json").write_text(json.dumps(context))

    def compare(self):
        self.save(self.candidate, self.report, self.context)
        return ev.compare(self.baseline, self.candidate, "quick")

    def test_actual_native_smoke_is_two_real_cases_not_a_quick_bank(self):
        smoke, _ = ev.read_object(SMOKE)
        expected = {(task, 0) for task in CONFIG["public_tasks"]}
        indexed = ev.index_episodes(smoke, expected, self.context["settings"])
        self.assertEqual(len(indexed), 2)
        self.report = smoke
        with self.assertRaisesRegex(ValueError, "missing="):
            self.compare()
        for name in ev.BANKS:
            self.assertEqual(len(ev.public_cases(CONFIG, name)), CONFIG[name]["episodes"])

    def test_scores_failures_and_pairs_in_permuted_report(self):
        self.report["episodes"].reverse()
        rows = self.report["episodes"]
        rows[0].update(score=None, failure_code="policy_timeout")
        rows[1].update(score=3.0, failure_code="policy_crashed")
        rows[2].update(score=110.0, success=True)
        rows[3].update(score=1.0, end_reason="act_budget_exceeded")
        self.report["breakdown"][rows[0]["task"]] = 114 / 4
        self.report["total"] = 114 / 8
        result = self.compare()
        self.assertEqual(result["completion_gains"], 1)
        self.assertEqual(result["official_total_delta"], 114 / 8)
        self.assertEqual(result["policy_failures"], {"baseline": 0, "candidate": 2})
        by_case = {(p["task"], p["seed"]): p for p in result["pairs"]}
        failure = by_case[(rows[0]["task"], rows[0]["seed"])]
        self.assertIsNone(failure["candidate"]["score"])
        self.assertEqual(failure["candidate_points"], 0)
        self.assertEqual(failure["candidate"]["act"], rows[0]["act"])

    def test_invalid_episode_rows(self):
        for edit, message in [
            ({"task": "extra"}, "coverage"), ({"seed": True}, "task/seed"), ({"seed": 1}, "duplicate"),
            ({"failure_code": "infra_error"}, "unscored"), ({"failure_code": "unknown"}, "unscored"),
            ({"score": None}, "missing"), ({"score": float("nan")}, "non-finite"),
            ({"score": False}, "score"), ({"success": 0}, "success"), ({"steps": 17}, "step cap"),
            ({"end_reason": "done"}, "end_reason"),
            ({"end_reason": "step_limit", "failure_code": "policy_timeout"}, "contradictory"),
            ({"success": True, "failure_code": "policy_crashed"}, "contradictory"),
        ]:
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, message):
                report = copy.deepcopy(self.report)
                report["episodes"][0].update(edit)
                self.save(self.candidate, report, self.context)
                ev.compare(self.baseline, self.candidate, "quick")

    def test_bad_score_and_settings(self):
        for key, value in (("scorer", "engine-v1"), ("error", "startup failed"), ("total", 7),
                           ("act_budget_s", 60), ("breakdown", {"wrong": 0})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.save(self.candidate, {**self.report, key: value}, self.context)
                ev.compare(self.baseline, self.candidate, "quick")
        for key, value in (("warmup_acts", 0), ("scenario_seconds", 90), ("judged", 1), ("max_steps", 40),
                           ("act_timeout", 0), ("camera_configuration", "wrist"), ("room", "real_cell"),
                           ("safety_stop", "enforce")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                settings = {**self.context["settings"], key: value}
                self.save(self.candidate, self.report, {**self.context, "settings": settings})
                ev.compare(self.baseline, self.candidate, "quick")

    def test_bound_immutable_context(self):
        for key, value in (("git_sha", "main"), ("weights_manifest_sha256", None),
                           ("pack_revision", "f" * 40), ("release_sha256", "0" * 64),
                           ("execution_mode", "official-image"), ("bank", "promotion"),
                           ("engine_revision", "b" * 40), ("runtime_revision", "sha256:" + "b" * 64),
                           ("platform", "linux/arm64"), ("hardware", "different CPU")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.save(self.candidate, self.report, {**self.context, key: value})
                ev.compare(self.baseline, self.candidate, "quick")
        self.save(self.candidate, self.report, self.context)
        with (self.candidate / "report.json").open("a") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "report SHA256"):
            ev.compare(self.baseline, self.candidate, "quick")

    def test_image_and_weight_provenance(self):
        image = RELEASE["image"]
        self.context.update(execution_mode="official-image", platform="linux/arm64")
        del self.context["runtime_revision"]
        prov = {"git_sha": self.context["git_sha"], "hf_repo": None, "hf_sha": None,
                "weights_dir": "/tmp/weights", "tree_sha256": DIGEST,
                "image_manifest_digest": image["manifest_digest"],
                "image_platform_digest": image["platform_digests"]["linux/arm64"]}
        self.report.update(provenance=prov, label="PRACTICE RESULT")
        self.save(self.baseline, self.report, self.context)
        self.assertEqual(self.compare()["paired_cases"], 8)
        for key, value in (("git_sha", "b"*40), ("image_manifest_digest", DIGEST),
                           ("image_platform_digest", DIGEST), ("tree_sha256", "a"*64),
                           ("weights_dir", None)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                report = {**self.report, "provenance": {**prov, key: value}}
                self.save(self.candidate, report, self.context)
                ev.compare(self.baseline, self.candidate, "quick")
        prov.update(hf_repo="example/weights", hf_sha="b" * 40)
        del self.context["weights_manifest_sha256"]
        with self.assertRaisesRegex(ValueError, "local weights"):
            self.compare()  # --weights-dir overrides --model, even with a valid HF pin
        prov["weights_dir"] = None
        self.assertEqual(self.compare()["paired_cases"], 8)
        prov["hf_sha"] = "main"
        with self.assertRaisesRegex(ValueError, "hf_sha"):
            self.compare()

    def test_command_line(self):
        cmd = [sys.executable, "-m", "evaluation.compare", "--bank", "quick",
               str(self.baseline), str(self.candidate)]
        self.save(self.candidate, self.report, self.context)
        result = subprocess.run(cmd, cwd=ev.ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout)["paired_cases"], 8)
        (self.candidate / "report.json").write_text('{"total":0,"total":1}')
        result = subprocess.run(cmd, cwd=ev.ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("duplicate JSON field total", result.stderr)

    def test_bank_bundle_refuses_existing_directory(self):
        before = (self.baseline / "report.json").read_bytes()
        result = subprocess.run(
            [sys.executable, "-m", "evaluation.run_bank", "--mode", "native", "--bank", "quick",
             "--engine", "http://127.0.0.1:1", "--weights", str(self.candidate),
             "--output", str(self.baseline)],
            cwd=ev.ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot reserve new bundle", result.stderr)
        self.assertEqual((self.baseline / "report.json").read_bytes(), before)
        self.assertFalse((self.baseline / "run.json").exists())

    def test_seed_limited_bundle_validates_only_selected_cases(self):
        self.candidate.mkdir()
        raw = SMOKE.read_bytes()
        (self.candidate / "report.json").write_bytes(raw)
        selected = {(task, 0) for task in CONFIG["public_tasks"]}
        run_bank.finish_bundle(self.candidate, self.context, selected, CONFIG, PACK, RELEASE, RELEASE_HASH)
        context, _ = ev.read_object(self.candidate / "context.json")
        self.assertEqual(context["report_sha256"], hashlib.sha256(raw).hexdigest())
        with self.assertRaisesRegex(ValueError, "case coverage mismatch"):
            ev.compare(self.baseline, self.candidate, "quick")

    def test_incomplete_stdout_and_logs_survive_failed_bundle(self):
        self.candidate.mkdir()
        command = [sys.executable, "-c", 'import sys; print("{"); print("runner stopped", file=sys.stderr); sys.exit(2)']
        code = run_bank.run_launcher(command, ev.ROOT, os.environ, self.candidate, {})
        self.assertEqual(code, 2)
        with self.assertRaises(ValueError):
            run_bank.finish_bundle(self.candidate, self.context, ev.public_cases(CONFIG, "quick"),
                                   CONFIG, PACK, RELEASE, RELEASE_HASH)
        self.assertEqual((self.candidate / "report.json").read_text(), "{\n")
        self.assertEqual((self.candidate / "practice.log").read_text(), "runner stopped\n")
        self.assertFalse((self.candidate / "context.json").exists())

    @unittest.skipUnless(os.environ.get("RC_TEST_OFFICIAL_WRITER"), "requires participant pack runner environment")
    def test_current_pack_writer_and_aggregator(self):
        from practice.cli import _score_json
        from rc_runner.episode import EpisodeResult
        from rc_runner.practice import report
        from rc_runner.scoring import aggregate
        tasks = CONFIG["public_tasks"]
        rows = []
        for task in tasks:
            for seed in CONFIG["quick"]["seeds"]:
                row = EpisodeResult(ordinal=len(rows) + 1, task_id=task, seed=seed)
                if seed < 2:
                    row.completed, row.success, row.score = True, seed == 0, 107.123456789 if seed == 0 else 1.5
                else:
                    row.failure_code = "policy_timeout"
                    row.score = None if seed == 2 else 2.5
                rows.append(row)
        official = aggregate(rows, tasks)
        self.assertIsNone(official.failure_code)
        self.report = report(official.score(), rows, self.report["startup"])
        result = self.compare()
        self.assertEqual(result["candidate"]["total"], official.total)
        self.assertEqual(result["completion_gains"], 2)
        self.assertEqual(result["policy_failures"]["candidate"], 4)

        # Exercise the official image launcher's JSON envelope without starting Docker.
        image = RELEASE["image"]
        prov = {"git_sha": self.context["git_sha"], "weights_dir": "/unit-test/weights",
                "hf_repo": None, "hf_sha": None, "tree_sha256": DIGEST,
                "image_manifest_digest": image["manifest_digest"],
                "image_platform_digest": image["platform_digests"]["linux/arm64"]}
        self.context.update(execution_mode="official-image", platform="linux/arm64")
        payload = _score_json(self.report, prov, "PRACTICE RESULT")
        self.report = json.loads(payload)
        self.save(self.baseline, self.report, self.context)
        generated = self.candidate.with_name("generated")
        generated.mkdir()
        fixture = generated / "official-writer.json"
        fixture.write_text(payload + "\n")
        cmd = [sys.executable, "-c",
               'from pathlib import Path; import sys; sys.stdout.write(Path(sys.argv[1]).read_text()); '
               'print("writer log", file=sys.stderr)', str(fixture)]
        self.assertEqual(run_bank.run_launcher(cmd, ev.ROOT, os.environ, generated, {}), 0)
        run_bank.finish_bundle(generated, self.context, ev.public_cases(CONFIG, "quick"),
                               CONFIG, PACK, RELEASE, RELEASE_HASH)
        result = ev.compare(self.baseline, generated, "quick")
        self.assertEqual(result["official_total_delta"], 0)
        context = result["candidate"]["context"]
        self.assertEqual(context["image_platform_digest"], prov["image_platform_digest"])
        self.assertEqual(context["settings_sha256"], run_bank.digest(self.context["settings"]))
        self.assertEqual(context["report_sha256"], hashlib.sha256((payload + "\n").encode()).hexdigest())
        self.assertEqual((generated / "practice.log").read_text(), "writer log\n")
