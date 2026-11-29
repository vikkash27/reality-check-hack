"""Failure admission and exact command-history regressions (CPU only)."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from .records import audit, validate_episode


class RecordValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        (self.base / "view.png").write_bytes(b"path validation fixture")
        self.path = self.base / "episode.json"
        self.episode = dict(
            schema_version="rc-teacher-v1",
            episode_id="one",
            parent_id="p1",
            task_id="ours_tray_b16",
            room_id="workshop",
            phrase_id="phrase",
            instruction="Put bolt in tray.",
            source="simulator_teacher",
            seed=2000000,
            split="train",
            success=True,
            accepted=True,
            replay_verified=True,
            protective_stop=None,
            fps=20,
            initial_command_target=[0.0] * 6,
            source_manifest_sha256="a" * 64,
            source_pack_sha256="b" * 64,
            goal_images=dict.fromkeys(("wrist", "left", "right"), "view.png"),
            frames=[
                dict(
                    timestamp=0.0,
                    observation_state=[0.0] * 6 + [1.0],
                    command_target=[0.025] * 6 + [0.2],
                    command_target_before=[0.0] * 6,
                    applied_increment=[0.025] * 6 + [0.2],
                    status="applied",
                    images=dict.fromkeys(("wrist", "left", "right"), "view.png"),
                )
            ],
        )

    def write(self, episode=None):
        self.path.write_text(json.dumps(self.episode if episode is None else episode))
        return self.path

    def test_good_record(self):
        self.assertTrue(validate_episode(self.write())[1])

    def test_early_unsupported_attempt_needs_no_instruction(self):
        self.episode.update(
            success=False,
            accepted=False,
            replay_verified=False,
            status="unsupported",
            unsupported=True,
            frames=[],
        )
        del self.episode["instruction"]
        del self.episode["phrase_id"]
        rows, counts = audit([self.write()])
        self.assertFalse(rows[0][2])
        self.assertEqual(
            counts,
            dict(attempted=1, successful=0, accepted=0, excluded=1, unsupported=1),
        )

    def test_failed_short_partial_trace_excluded(self):
        self.episode.update(success=False, accepted=False, replay_verified=False)
        self.episode["frames"] = [dict(status="requested_not_applied")]
        self.assertFalse(validate_episode(self.write())[1])

    def test_protective_stop_or_missing_replay_excluded(self):
        for field, value in [
            ("protective_stop", dict(limit="joint:J3")),
            ("replay_verified", False),
        ]:
            candidate = copy.deepcopy(self.episode)
            candidate[field] = value
            candidate["accepted"] = False
            self.assertFalse(validate_episode(self.write(candidate))[1])

    def test_bad_accepted_fields(self):
        for field, value in [
            ("instruction", ""),
            ("fps", 19),
            ("source_pack_sha256", "bad"),
            ("success", "true"),
        ]:
            with self.subTest(field=field):
                candidate = copy.deepcopy(self.episode)
                candidate[field] = value
                with self.assertRaises(ValueError):
                    validate_episode(self.write(candidate))

    def test_bad_accepted_frame_rejected(self):
        cases = [
            ("status", "requested_not_applied"),
            ("timestamp", 0.05),
            ("images", {"wrist": "view.png"}),
            ("command_target", [0.2] * 6 + [0.2]),
            ("applied_increment", [0.1] * 6 + [0.2]),
            ("command_target_before", [0.1] * 6),
            ("observation_state", [0.0] * 6 + [float("nan")]),
        ]
        for field, value in cases:
            with self.subTest(field=field):
                candidate = copy.deepcopy(self.episode)
                candidate["frames"][0][field] = value
                with self.assertRaises(ValueError):
                    validate_episode(self.write(candidate))

    def test_j6_discontinuity_rejected_without_unwrap(self):
        self.episode["frames"][0]["command_target"][5] = 6.2831853
        self.episode["frames"][0]["applied_increment"][5] = 6.2831853
        with self.assertRaisesRegex(ValueError, "exceeds event limit"):
            validate_episode(self.write())

    def test_image_escape_rejected(self):
        self.episode["goal_images"]["right"] = "../outside.png"
        with self.assertRaises(ValueError):
            validate_episode(self.write())

    def test_partition_crossing_rejected(self):
        first = self.write()
        second = self.base / "other.json"
        other = copy.deepcopy(self.episode)
        other.update(episode_id="two", split="test")
        second.write_text(json.dumps(other))
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            audit([first, second])


if __name__ == "__main__":
    unittest.main()
