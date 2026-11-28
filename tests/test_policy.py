"""Focused tests of the shared backend/competition boundary; standard library only."""
from __future__ import annotations

import contextlib
import copy
import base64
import io
import json
import os
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from rc_sdk.contract import observation_error

from policy.actions import format_actions
from policy.entrypoint import TeamPolicy
from scripts.make_smoke_weights import write_smoke_config


@lru_cache(maxsize=1)
def _sample_observation() -> dict:
    samples = Path(__file__).resolve().parents[1] / "scripts/sample_obs"

    def jpeg(name):
        return base64.b64encode((samples / f"{name}.jpg").read_bytes()).decode("ascii")

    views = ("wrist", "left", "right")
    return {
        "schema_version": 3, "episode_id": "episode-a", "step": 0,
        "task_id": "bolt_to_tray", "instruction": "Move the bolt to the tray.",
        "images": {view: jpeg(view) for view in views},
        "goal": {view: jpeg(f"goal-{view}") for view in views},
        "proprio": {
            "joint_pos": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
            "joint_vel": [0.0] * 6, "gripper": 0.7,
            "ee_pos": [0.5254, -0.0664, 0.3974],
            "ee_quat": [-0.00399741, 0.00645401, 0.99997064, -0.0010422],
        },
    }


def observation(episode: str = "episode-a", step: int = 0) -> dict:
    result = copy.deepcopy(_sample_observation())
    result.update(episode_id=episode, step=step)
    return result


class BoundaryTests(unittest.TestCase):
    def test_complete_chunk_and_clamps(self):
        result = format_actions([[0.1, -0.1, 0, 0, 0, 0, 1.5], [0] * 7])
        self.assertEqual(result["type"], "action_chunk")
        self.assertEqual(result["chunk_len"], 2)
        self.assertEqual(result["actions"][0]["values"], [0.05, -0.05, 0, 0, 0, 0])
        self.assertEqual(result["actions"][0]["gripper"], 1)
        self.assertEqual(set(result["actions"][0]), {"type", "values", "gripper"})

    def test_single_action_and_invalid_chunk_rejection(self):
        self.assertEqual(format_actions([[0] * 7])["type"], "joint_delta")
        for rows in [[], [[0] * 7] * 17, [[0] * 6], [[0] * 7, [0] * 6]]:
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                format_actions(rows)

    def test_nonfinite_and_nonnumeric_commands_rejected(self):
        for bad in [float("nan"), float("inf"), 10 ** 1000, True, "0.1"]:
            with self.subTest(type=type(bad)), self.assertRaises(ValueError):
                format_actions([[0] * 6 + [bad]])

    def test_clipping_is_reported_only_after_whole_chunk_validation(self):
        clips = []
        on_clip = lambda *event: clips.append(event)
        format_actions([[0.1, 0, 0, 0, 0, 0, -0.2]], on_clip=on_clip)
        self.assertEqual(clips, [(0, 0, 0.1, 0.05), (0, 6, -0.2, 0.0)])
        clips.clear()
        with self.assertRaises(ValueError):
            format_actions([[0.1] * 7, [float("nan")] * 7], on_clip=on_clip)
        self.assertEqual(clips, [])

    def test_max_actions_is_a_strict_control_horizon(self):
        for limit in [0, 17, True, 1.0]:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                format_actions([[0] * 7], max_actions=limit)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"RC_WEIGHTS_DIR": str(self.directory)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def config(self, **changes):
        value = {"config_version": 1, "backend": "hold", "chunk_size": 16}
        value.update(changes)
        (self.directory / "policy_config.json").write_text(json.dumps(value))

    def loaded(self):
        self.config()
        policy = TeamPolicy()
        with contextlib.redirect_stdout(io.StringIO()):
            policy.load()
        return policy

    def test_hold_is_explicit_and_deterministic(self):
        policy = self.loaded()
        self.assertIsNone(observation_error(observation()))
        first = policy.act(observation())
        self.assertEqual(len(first["actions"]), 16)
        self.assertEqual(first["actions"][0]["values"], [0] * 6)
        self.assertEqual(first["actions"][0]["gripper"], 0.7)
        expected = copy.deepcopy(first)
        first["actions"][0]["values"][0] = 999
        self.assertEqual(policy.act(observation()), expected)

    def test_duplicate_does_not_advance_and_new_episode_resets(self):
        policy = self.loaded()

        class RecordingBackend:
            def __init__(self):
                self.resets, self.calls = [], 0

            def reset(self, episode_id):
                self.resets.append(episode_id)

            def predict_actions(self, obs):
                self.calls += 1
                return [[0] * 6 + [0.4]]

        backend = RecordingBackend()
        policy._backend = backend
        action = policy.act(observation())
        policy.act(observation(step=16))
        self.assertEqual(policy.act(observation()), action)
        self.assertEqual(backend.calls, 2)
        policy.act(observation("episode-b"))
        self.assertEqual(backend.resets, ["episode-a", "episode-b"])
        self.assertEqual(backend.calls, 3)

    def test_official_repeated_warmup_does_not_leak_into_real_episode(self):
        policy = self.loaded()
        with patch.object(policy._backend, "predict_actions", wraps=policy._backend.predict_actions) as infer:
            with patch.object(policy._backend, "reset", wraps=policy._backend.reset) as reset:
                for _ in range(3):
                    policy.act(observation("warmup-0123456789ab", 0))
                self.assertEqual(infer.call_count, 1)
                policy.act(observation("real-episode", 0))
                self.assertEqual(infer.call_count, 2)
                self.assertEqual([call.args for call in reset.call_args_list],
                                 [("warmup-0123456789ab",), ("real-episode",)])

    def test_direct_call_rejects_bad_envelope_before_backend_mutation(self):
        policy = self.loaded()
        bad_version = observation()
        bad_version["schema_version"] = 3.0
        missing_goal = observation()
        del missing_goal["goal"]["right"]
        with patch.object(policy._backend, "reset") as reset:
            with patch.object(policy._backend, "predict_actions") as infer:
                for invalid in [bad_version, missing_goal]:
                    with self.assertRaises(ValueError):
                        policy.act(invalid)
                reset.assert_not_called()
                infer.assert_not_called()

    def test_clip_diagnostics_are_bounded_and_duplicates_not_counted_twice(self):
        policy = self.loaded()
        output = io.StringIO()
        with patch.object(policy._backend, "predict_actions", return_value=[[0.1] * 6 + [1.2]]):
            with contextlib.redirect_stdout(output):
                first = policy.act(observation(step=0))
                self.assertEqual(policy.act(observation(step=0)), first)
                policy.act(observation(step=1))
                policy.act(observation(step=2))
        self.assertEqual(policy._clipped_requests, 3)
        self.assertEqual(policy._clipped_values, [3] * 7)
        self.assertEqual(output.getvalue().count('"event": "command_clipping"'), 2)
        self.assertEqual(set(first), {"type", "values", "gripper"})


    def test_missing_mount_invalid_config_and_unknown_backend_fail(self):
        with self.assertRaises(FileNotFoundError):
            TeamPolicy().load()
        for change in [{"backend": "typo"}, {"chunk_size": 17}, {"chunk_size": True},
                       {"config_version": 2}, {"config_version": True}]:
            self.config(**change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                TeamPolicy().load()

    def test_flux_without_snapshot_config_fails_clearly(self):
        self.config(backend="flux")
        with self.assertRaisesRegex(ValueError, "requires a 'flux' configuration object"):
            TeamPolicy().load()

    def test_failed_reload_cannot_use_previous_backend(self):
        policy = self.loaded()
        self.config(backend="typo")
        with self.assertRaises(ValueError):
            policy.load()
        with self.assertRaisesRegex(RuntimeError, "not loaded"):
            policy.act(observation())


class SmokeConfigTests(unittest.TestCase):
    def test_container_user_can_read_smoke_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config = write_smoke_config(Path(directory))
            self.assertTrue(config.stat().st_mode & 0o004)

    def test_existing_non_smoke_or_non_object_files_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "policy_config.json"
            for existing in ['{"backend":"flux"}', "[]", "null", "broken-json"]:
                path.write_text(existing)
                with self.subTest(existing=existing), self.assertRaises(ValueError):
                    write_smoke_config(output)
                self.assertEqual(path.read_text(), existing)

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlink support")
    def test_configuration_symlink_is_not_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "smoke"
            config = write_smoke_config(output)
            target = Path(directory) / "existing.json"
            target.write_bytes(config.read_bytes())
            original = target.read_bytes()
            config.unlink()
            config.symlink_to(target)
            with self.assertRaises(ValueError):
                write_smoke_config(output, chunk_size=8)
            self.assertTrue(config.is_symlink())
            self.assertEqual(target.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
