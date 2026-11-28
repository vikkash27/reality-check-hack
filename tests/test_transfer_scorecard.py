"""Checks for the private local-transfer suite validator and downloaded evidence."""

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.transfer_scorecard.collect import confirm_journal, measured_usage
from evaluation.transfer_scorecard.launch import PUBLIC, ROOMS, read_suite


class TransferScorecardTests(unittest.TestCase):
    def test_suite_requires_four_distinct_rooms_and_seeds_per_family(self):
        hidden = [f"local_fixture_{i}" for i in range(1, 5)]
        manifest = {
            "schema": 1, "split": "evaluation_only", "max_steps": 1200, "act_budget_s": 60,
            "camera_configuration": "three_view", "scoring_safety": "measure", "profile": "public",
            "pack": "demo", "held_out_definitions": [
                {"task_id": task, "wire_id": str(i), "visibility": "hidden"}
                for i, task in enumerate(hidden, 1)
            ],
            "cases": [
                {"task": task, "seed": 10 * n + i, "repetition": i, "room": room,
                 "weight": 1 if task in PUBLIC else 1.5,
                 "segment": "public" if task in PUBLIC else "held_out"}
                for n, task in enumerate([*PUBLIC, *hidden])
                for i, room in enumerate(sorted(ROOMS), 1)
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "suite.json"
            path.write_text(json.dumps(manifest))
            suite, hidden_defs, protocol = read_suite(path)
            self.assertEqual(len(suite["cases"]), 24)
            self.assertEqual(len(hidden_defs), 4)
            self.assertEqual(protocol["act_budget_s"], 60)
            manifest["cases"][-1]["seed"] = manifest["cases"][0]["seed"]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "24 distinct seeds"):
                read_suite(path)

    def test_usage_counts_real_overlap_and_allocated_core_seconds(self):
        bundles = [
            {"runtime": {"started": start, "finished": end}}
            for start, end in ((10, 14), (11, 13), (13, 15), (13, 14))
        ]
        launch = {"cpu": 2, "memory_mib": 4096, "dispatched_at": 9, "finished_at": 17}
        usage = measured_usage(bundles, launch)
        self.assertEqual(usage["overlapping_workers_peak"], 3)
        self.assertEqual(usage["reserved_cpu_core_seconds"], 18)
        self.assertEqual(usage["reserved_memory_gib_seconds"], 36)
        self.assertEqual(usage["dispatch_to_download_wall_seconds"], 8)

    def test_journal_checks_transport_and_applied_state_chain(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "journals").mkdir()
            digest = hashlib.sha256(b"a\nb").hexdigest()
            rows = [
                {"type": "step", "substep_hashes": ["a", "b"]},
                {"type": "episode_end", "steps": 2, "state_chain_digest": digest},
            ]
            compressed = gzip.compress("\n".join(json.dumps(row) for row in rows).encode())
            (root / "journals/episode-1.jsonl.gz").write_bytes(compressed)
            bundle = {"row": {"ordinal": 1, "steps": 2, "state_chain_sha256": digest},
                      "journal_sha256": hashlib.sha256(compressed).hexdigest()}
            confirm_journal(root, bundle, root / "checked.jsonl")
            bundle["row"]["steps"] = 1
            with self.assertRaisesRegex(ValueError, "state-chain mismatch"):
                confirm_journal(root, bundle, root / "checked.jsonl")


if __name__ == "__main__":
    unittest.main()
