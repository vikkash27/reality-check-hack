import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.episode_review.learner import materialise
from data_pipeline.episode_review.store import batch, make_export, read, reconcile


class EpisodeReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = self.root / "review"
        self.row = dict(
            episode_hash="a" * 64,
            action_hash="b" * 64,
            family="washer-tray",
            stage="force_stop",
            split="dev",
            gate="critic_recovery",
            reasons=["native_force_stop"],
        )
        self.receipt = batch(self.store, [self.row, self.row], {})

    def test_retry_and_overlapping_batch(self):
        self.assertEqual(self.receipt, batch(self.store, [self.row], {}))
        other = dict(self.row, episode_hash="c" * 64, split="final", gate="excluded")
        batch(self.store, [self.row, other], {})
        result = materialise(self.store, self.root / "learner")
        self.assertEqual(result["unique_episode_actions"], 2)
        self.assertEqual(result["windows"], 0)
        queue = read(Path(result["dataset"]) / "recovery-review.json")
        self.assertFalse(any(row["fit_critic"] for row in queue))
        self.assertEqual(materialise(self.store, self.root / "learner"), result)

    def test_review_is_bound_to_exact_source_and_cannot_promote_failure(self):
        manifest = read(Path(self.receipt["manifest"]))
        for field, value in [
            ("episode_hash", "c" * 64),
            ("action_hash", "d" * 64),
            ("record_hash", "e" * 64),
            ("decision", "imitation"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                export = make_export(manifest)
                export["rows"][0][field] = value
                reconcile(manifest, export)
        for n in (0, 2):
            export = make_export(manifest)
            export["rows"] *= n
            with self.assertRaises(ValueError):
                reconcile(manifest, export)

    def test_adjudication_persists_across_discovery(self):
        export = read(Path(self.receipt["export"]))
        export["rows"][0].update(
            reviewer="practice reviewer",
            decision="hold",
            annotations=[
                dict(
                    field="first_contacted_body",
                    value=None,
                    provenance="unknown",
                    confidence="unknown",
                    source="occluded in wrist frame",
                )
            ],
        )
        path = self.root / "returned.json"
        path.write_text(json.dumps(export))
        reviewed = batch(self.store, [self.row], {}, path)
        self.assertEqual(reviewed["counts"]["manual_review"], 1)
        self.assertEqual(reviewed, batch(self.store, [self.row], {}))
        self.assertEqual(reviewed, batch(self.store, [self.row], {}, path))

    def test_no_sealed_imitation_and_no_conflicting_records(self):
        for fields in [
            dict(split="final"),
            dict(split="dev", gate="imitation"),
            dict(split="train", gate="imitation", action_hash=None),
        ]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                batch(self.store, [dict(self.row, **fields)], {})
        with self.assertRaises(ValueError):
            batch(self.store, [self.row, dict(self.row, action_hash="c" * 64)], {})

    def test_same_learner_window_deduplicates_with_episode_provenance(self):
        payload = b"fixture-applied-window"
        sha = hashlib.sha256(payload).hexdigest()
        records = []
        for parent in ["one", "two"]:
            shard = self.root / parent
            shard.mkdir()
            (shard / "window.npz").write_bytes(payload)
            window = {
                "parent": parent,
                "file": "window.npz",
                "sha256": sha,
                "split": "train",
                "instruction": "place the washer",
                "frame": 0,
            }
            producer = {
                "source": {"episodes": {parent: {"split": "train"}}},
                "windows": [window],
            }
            path = shard / "manifest.json"
            path.write_text(json.dumps(producer))
            records.append(
                dict(
                    self.row,
                    episode_hash=hashlib.sha256(parent.encode()).hexdigest(),
                    parent=parent,
                    split="train",
                    gate="imitation",
                    source={
                        "shard": parent,
                        "manifest": "manifest.json",
                        "manifest_sha256": hashlib.sha256(
                            path.read_bytes()
                        ).hexdigest(),
                        "windows": [window],
                    },
                )
            )
        batch(self.store, records, {"native_root": str(self.root)})
        result = materialise(self.store, self.root / "learner")
        self.assertEqual(
            (result["windows"], result["duplicate_windows_removed"]), (1, 1)
        )
        [sample] = read(Path(result["dataset"]) / "manifest.json")["windows"]
        self.assertEqual(len(sample["also_recorded_at"]), 1)
        self.assertNotEqual(sample["also_recorded_at"][0]["episode"], sample["parent"])

    def test_candidate_is_diagnostic_and_enrollment_is_pinned(self):
        from data_pipeline.episode_review.candidate import review_candidate

        records = [
            {
                "type": "episode_start",
                "protocol": "native_in_process",
                "seed": 2000000,
                "task_id": "mixed",
            },
            {
                "type": "step",
                "step": 0,
                "action": {"type": "joint_delta", "values": [0] * 6, "gripper": 1},
            },
            {"type": "episode_end", "success": True, "score": 1.0},
        ]
        journal = self.root / "case.jsonl"
        journal.write_text("".join(json.dumps(r) + "\n" for r in records))
        spec = {
            "schema": "bespoke-native-practice/v1",
            "scope": "team_practice",
            "split": "dev",
            "policy": "end_to_end_bespoke",
            "initialisation": "from_scratch",
            "privileged_policy_inputs": False,
            "checkpoint_sha256": "a" * 64,
            "initial_checkpoint_sha256": "b" * 64,
            "reset_sha256": "c" * 64,
            "seed": 2000000,
            "family": "mixed",
            "journal": journal.name,
            "journal_sha256": hashlib.sha256(journal.read_bytes()).hexdigest(),
        }
        enrollment = self.root / "candidate.json"
        enrollment.write_text(json.dumps(spec))
        [row] = review_candidate(enrollment)
        self.assertEqual(
            (row["source_role"], row["gate"]), ("bespoke_candidate", "manual_review")
        )
        self.assertFalse(row["fit_imitation"])
        for changes in ({"scope": "official"}, {"journal_sha256": "f" * 64}):
            enrollment.write_text(json.dumps(dict(spec, **changes)))
            with self.assertRaises(ValueError):
                review_candidate(enrollment)

    def test_unknown_label_needs_unknown_value(self):
        manifest = read(Path(self.receipt["manifest"]))
        export = make_export(manifest)
        export["rows"][0]["annotations"] = [
            dict(
                field="first_contact",
                value="washer",
                provenance="unknown",
                confidence="unknown",
                source="camera",
            )
        ]
        with self.assertRaises(ValueError):
            reconcile(manifest, deepcopy(export))
