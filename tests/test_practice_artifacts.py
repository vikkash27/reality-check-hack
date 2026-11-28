"""Replay alignment and provenance checks for the Mac benchmark imports."""

import base64
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.bench_server import ROOT, BenchStore, launch_command
from evaluation.practice_artifacts import CAMERAS, artifact, install, modal_reports


class ArtifactTests(unittest.TestCase):
    def test_camera_replay_preserves_real_steps_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            journal = root / "episode-1.jsonl"
            jpeg = base64.b64encode(b"\xff\xd8" + b"A" * 90 + b"\xff\xd9").decode()
            views = dict.fromkeys(CAMERAS, jpeg)
            records = [
                {"type": "episode_start", "task_id": "bolt_to_tray", "seed": 14},
                {"type": "reset", "response": {"observation": {"images": views, "goal": views}}},
                {"type": "final_observation", "step": 9, "observation": {"images": views}},
                {"type": "episode_end", "steps": 9},
            ]
            journal.write_text("\n".join(json.dumps(row) for row in records))
            report = {"episodes": [{"task": "bolt_to_tray", "seed": 14, "steps": 9, "success": True, "score": 92}]}
            folder = install("captured", "Public", report, {}, root, root)
            replay = artifact(root, "captured")["replays"]["episode-1"]
            self.assertEqual(replay["frames"], [0, 9])
            self.assertEqual(replay["score"], 92)
            self.assertEqual(len(replay["reset_cameras_sha256"]["current"]), 3)
            self.assertEqual((folder / "episode-1/9-left.jpg").read_bytes(), base64.b64decode(jpeg))
            self.assertIsNone(artifact(root, "../captured"))
            with self.assertRaises(FileExistsError):
                install("captured", "Public", report, {}, root, root)
            with self.assertRaisesRegex(ValueError, "disagree"):
                install("mismatch", "Public", {"episodes": [{**report["episodes"][0], "steps": 8}]}, {}, root, root)

    def test_modal_bank_keeps_matched_rows_and_reports_real_timing_units(self):
        folder = ROOT / "evaluation/evidence/paired_policy_bank"
        reports = {arm: report for arm, _, report, _ in modal_reports(folder)}
        self.assertEqual(reports["flux_v1"]["total"], 0)
        self.assertAlmostEqual(reports["hybrid"]["total"], 48.54405468937996)
        self.assertEqual(len(reports["hybrid"]["episodes"]), 8)
        self.assertFalse(reports["hybrid"]["protocol"]["official_submission"])
        self.assertEqual(reports["flux_v1"]["episodes"][0]["act"]["total_s"], 11.698324)

    def test_native_comparison_suite_uses_frozen_seed_and_pinned_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = BenchStore(root=root, native_pack=root / "pack")
            self.assertEqual({suite["id"] for suite in store.suites}, {"smoke", "quick", "public", "paired"})
            record = {
                "candidate": "release", "suite": "paired", "engine": "http://127.0.0.1:18091",
                "source_commit": "a" * 40, "native_pack": str(root / "pack"), "title": "Local candidate",
                "release": {"revision": "a" * 40, "repository": str(root), "weights_revision": "weights-pin"},
            }
            command = launch_command(root, record, root / "weights", root / "run")
            self.assertIn("evaluation.native_practice", command)
            self.assertEqual(command[command.index("--seeds") + 1], "872410")
            self.assertEqual(command[command.index("--weights-revision") + 1], "weights-pin")
            self.assertNotIn("--max-steps", command)


if __name__ == "__main__":
    unittest.main()
