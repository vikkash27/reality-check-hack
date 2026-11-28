import unittest
from unittest.mock import patch

from evaluation.playground import Playground, apply_fault, manual_action


class PlaygroundTests(unittest.TestCase):
    def setUp(self):
        self.lab = Playground("http://127.0.0.1:18094", "http://127.0.0.1:18095")
        self.lab.tasks = ["test_task"]
        self.initial = {"episode_id": "e", "step": 0, "done": False, "observation": {"step": 0},
                        "simulator_state": {"room_shown": "workshop", "target": [0] * 6}}

    def test_manual_controls_are_bounded(self):
        for joint in range(6):
            for direction in (-1, 1):
                action = manual_action({"mode": "jog", "joint": joint, "direction": direction}, .2)
                self.assertEqual(action["values"][joint], direction * .025)
                self.assertEqual(sum(abs(x) for x in action["values"]), .025)
                self.assertEqual(action["gripper"], .2)
        for joint, direction in ((-1, 1), (0, True), (True, 1), (0, 2)):
            with self.assertRaises(ValueError):
                manual_action({"mode": "jog", "joint": joint, "direction": direction}, 1)

    def test_faults_apply_to_each_row_without_changing_release_output(self):
        original = manual_action({"mode": "jog", "joint": 0, "direction": 1}, .2)
        chunk = {"type": "action_chunk", "actions": [original] * 3}
        self.assertIs(apply_fault(chunk, "none"), chunk)
        for row in apply_fault(chunk, "open_gripper")["actions"]:
            self.assertEqual(row["gripper"], 1)
        for row in apply_fault(chunk, "half_motion")["actions"]:
            self.assertEqual(row["values"][0], .0125)
        self.assertEqual(original["gripper"], .2)
        self.assertEqual(original["values"][0], .025)

    def test_rejects_invalid_reset_before_replacing_episode(self):
        self.lab.frame = self.initial
        for seed, room in ((True, None), (-1, None), (2**32, None), (1, "missing")):
            with self.assertRaises(ValueError):
                self.lab.reset({"task_id": "test_task", "seed": seed, "room": room})
        self.assertIs(self.lab.frame, self.initial)

    def test_step_tokens_protect_against_stale_tabs_and_record_applied_action(self):
        next_frame = {**self.initial, "done": True, "step": 1, "observation": {"step": 1},
                      "info": {"state_hash": "123", "applied": 1}}
        with patch("evaluation.playground.rpc", side_effect=[self.initial, next_frame]) as rpc:
            self.lab.reset({"task_id": "test_task", "seed": 9, "room": "office"})
            self.assertEqual(rpc.call_args.args[2]["options"], {"profile": "public", "room": "office"})
            with self.assertRaises(RuntimeError):
                self.lab.step({"episode_id": "e", "step": 1, "mode": "close"})
            with self.assertRaises(RuntimeError):
                self.lab.step({"episode_id": "e", "step": False, "mode": "close"})
            state = self.lab.step({"episode_id": "e", "step": 0, "mode": "close"})
            self.assertEqual(state["gripper_target"], 0)
            self.assertEqual(self.lab.trace()["actions"][0]["state_hash"], "123")
            with self.assertRaises(RuntimeError):
                self.lab.step({"episode_id": "e", "step": 1, "mode": "open"})
            self.assertEqual(rpc.call_count, 2)

    def test_policy_receives_observation_only_and_uncertain_step_requires_reset(self):
        with patch("evaluation.playground.rpc", side_effect=[
                self.initial, {"action": manual_action({"mode":"close"}, 1)}, OSError("unavailable")]) as rpc:
            self.lab.reset({"task_id": "test_task", "seed": 0})
            with self.assertRaises(OSError):
                self.lab.step({"episode_id": "e", "step": 0, "mode": "policy"})
            self.assertEqual(rpc.call_args_list[1].args[2], {"episode_id":"e", "step":0})
            self.assertIsNone(self.lab.frame)

    def test_shared_bench_engines_are_rejected(self):
        for port in (18090, 18091):
            with self.assertRaises(ValueError):
                Playground(f"http://localhost:{port}", "http://127.0.0.1:18095")
