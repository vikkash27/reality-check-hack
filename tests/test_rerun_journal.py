import base64
import importlib.util
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from evaluation.rerun_journal import expand_state, journal_paths, main, parse_episode

ROOT = Path(__file__).resolve().parents[1]
JPEG = (ROOT / "scripts/sample_obs/wrist.jpg").read_bytes()
B64 = base64.b64encode(JPEG).decode()


def compact(values):
    raw = struct.pack(f"<{len(values)}d", *values)
    return {"time": 0.0, "state_z": base64.b64encode(zlib.compress(raw, 9)).decode(), "state_n": len(values)}


def proprio(offset):
    return {"joint_pos": [offset + i for i in range(6)], "joint_vel": [0.0] * 6, "gripper": 1.0 - offset,
            "ee_pos": [0.5, -0.1, 0.4 - offset], "ee_quat": [1.0, 0.0, 0.0, 0.0]}


def journal_records():
    """The record shapes a judged practice run writes (rc_runner.episode / rc_runner.journal)."""
    images = {role: B64 for role in ("wrist", "left", "right")}
    observation = {"schema_version": 3, "task_id": "bolt_to_tray", "instruction": "Put the bolt in the tray.",
                   "images": images, "goal": images, "proprio": proprio(0.0)}
    step_obs = lambda k: {"schema_version": 3, "task_id": "bolt_to_tray", "proprio": proprio(k),
                          "image_digests": {"wrist": {"sha256": "0" * 64, "bytes": 1}}}
    chunk = {"type": "action_chunk", "actions": [
        {"type": "joint_delta", "values": [0.01] * 6, "gripper": 1.0},
        {"type": "joint_delta", "values": [-0.02] * 6, "gripper": 0.0}]}
    slim_body = {"schema_version": 3, "task_id": "bolt_to_tray", "instruction": "Put the bolt in the tray.",
                 "images": {"wrist": "<omitted 40000 chars sha256:abc>"}, "proprio": proprio(0.0),
                 "episode_id": "e1", "step": 0}
    return [
        {"type": "reset", "response": {"episode_id": "e1", "observation": observation,
                                       "simulator_state": compact([0.0, 1.0])}},
        {"type": "episode_start", "task_id": "bolt_to_tray", "seed": 4, "episode_id": "e1",
         "camera_configuration": "three_view", "camera_poses": None},
        {"type": "policy_request", "step": 0, "body": json.dumps(slim_body), "images": "omitted"},
        {"type": "policy_response", "step": 0, "status": 200},
        {"type": "clamped_action", "step": 0, "original": chunk, "clamped": chunk},
        {"type": "engine_response", "step": 0, "response": {"observation": step_obs(0.1),
                                                             "simulator_state": compact([0.1, 1.1])}},
        {"type": "engine_response", "step": 1, "response": {"observation": step_obs(0.2),
                                                             "simulator_state": compact([0.2, 1.2])}},
        {"type": "step", "task_id": "bolt_to_tray", "seed": 4, "step": 0, "action": chunk, "applied": 2,
         "done": False, "success": False, "act_ms": {"total": 12.5}},
        {"type": "held_action", "step": 2, "reason": "malformed"},
        {"type": "episode_end", "outcome": "failed", "steps": 3, "policy_seconds": 0.02},
        '{"type": "step", "step": 3, "torn',
    ]


class RerunJournalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)
        self.path = self.dir / "journals" / "episode-0.jsonl"
        self.path.parent.mkdir()
        lines = [r if isinstance(r, str) else json.dumps(r) for r in journal_records()]
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_parse_aligns_observations_actions_and_events(self):
        episode = parse_episode(self.path)
        self.assertEqual(episode.name, "bolt_to_tray_s4")
        self.assertEqual(episode.instruction, "Put the bolt in the tray.")
        self.assertEqual(set(episode.goal), {"wrist", "left", "right"})
        self.assertEqual(episode.goal["wrist"], JPEG)
        self.assertEqual(sorted(episode.frames), [0, 1, 2])
        self.assertEqual(set(episode.frames[0].images), {"wrist", "left", "right"})
        self.assertFalse(episode.frames[1].images)  # digests only
        # A /step response's observation belongs to the next step.
        self.assertAlmostEqual(episode.frames[1].proprio["gripper"], 0.9)
        self.assertAlmostEqual(episode.frames[2].proprio["gripper"], 0.8)
        self.assertEqual(episode.frames[0].action["values"][0], 0.01)
        self.assertEqual(episode.frames[1].action["values"][0], -0.02)
        self.assertEqual(episode.frames[0].chunk_len, 2)
        self.assertEqual(episode.frames[0].act_ms, 12.5)
        self.assertIn(("WARN", "held step: malformed"), episode.frames[2].events)
        self.assertTrue(any("clamped" in text for _, text in episode.frames[0].events))
        self.assertEqual(episode.end["outcome"], "failed")
        self.assertEqual(expand_state(episode.frames[2].sim_state)["state"], [0.2, 1.2])

    def test_directory_input_finds_episode_journals(self):
        self.assertEqual(journal_paths([str(self.dir)]), [self.path])

    @unittest.skipUnless(importlib.util.find_spec("rerun"), "rerun-sdk not installed")
    def test_writes_recording(self):
        out = self.dir / "review.rrd"
        self.assertEqual(main([str(self.path.parent), "--out", str(out)]), 0)
        self.assertGreater(out.stat().st_size, len(JPEG))


if __name__ == "__main__":
    unittest.main()
