"""Verify terminal substep accounting and the participant metadata boundary."""
import base64
import hashlib
from types import SimpleNamespace
import unittest

import numpy as np
from .benchmark import packet_for_policy, reset_image_hashes, run_episode


def wire(step=0):
    encoded = base64.b64encode(b"jpeg").decode()
    return dict(schema_version=3, step=step, instruction="Put the bolt in the tray.",
                images=dict.fromkeys(("wrist", "left", "right"), encoded),
                goal=dict.fromkeys(("wrist", "left", "right"), encoded), proprio={},
                task_id="private-task", seed=128, part_poses={"secret": True})


class FakeEnv:
    def configure_episode(self, *args):
        pass

    def reset(self, seed, options):
        self.step_count = 0
        self.target = np.zeros(6)
        self.spec = None
        self.protective_stop = None
        self.safety_peaks = {}
        return None

    def state_hash(self):
        return hashlib.sha256(str(self.step_count).encode()).hexdigest()

    def evaluate(self):
        goal = SimpleNamespace(goal=SimpleNamespace(part="bolt"), met=self.step_count == 2,
            pose_ok=True, released=True, at_rest=True, wrong_seat=None, distance=0., quality=1.)
        return SimpleNamespace(goals=[goal], violations=[])

    def step(self, action):
        self.step_count += 1
        self.target += action.values
        return SimpleNamespace(done=self.step_count == 2, success=self.step_count == 2,
                               score=100., quality=1., obs=None, limits={})


class SpyPolicy:
    def act(self, packet):
        if set(packet) != {"schema_version", "step", "instruction", "images", "goal", "proprio", "episode_id"}:
            raise AssertionError("privileged metadata reached participant")
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": [.01] * 6, "gripper": 1.} for _ in range(3)]}

    def diagnostics(self):
        return {"stage": "release"}


class RolloutAccountingTest(unittest.TestCase):
    def test_six_views_and_privileged_fields(self):
        packet = packet_for_policy(wire())
        self.assertNotIn("task_id", packet)
        self.assertNotIn("seed", packet)
        self.assertNotIn("part_poses", packet)
        views = reset_image_hashes(packet)
        self.assertEqual(len(views["per_view_jpeg_sha256"]), 6)
        self.assertEqual(views, reset_image_hashes(packet))

    def test_terminal_substep_is_hashed_and_unused_chunk_tail_is_not_applied(self):
        schema = SimpleNamespace(encode_obs=lambda spec, step, obs, quality: wire(step),
            parse_action=lambda response: [SimpleNamespace(values=np.array(a["values"]), gripper=a["gripper"])
                                           for a in response["actions"]])
        env = FakeEnv()
        row = run_episode(SimpleNamespace(schema=schema), env, SpyPolicy(), 1, None, "public", 1200)
        expected = hashlib.sha256()
        for _ in range(2):
            expected.update(np.asarray([.01] * 6 + [1.], dtype="<f8").tobytes())
        self.assertEqual(row["applied_action_sha256"], expected.hexdigest())
        self.assertEqual(row["steps"], 2)
        self.assertEqual(row["policy_calls"], 1)
        self.assertEqual(row["first_met_at_physics_step"], {"bolt": 2})
        self.assertEqual(sum(p["steps"] for p in row["phases"]), 2)
        self.assertEqual(row["final_state_sha256"], env.state_hash())


if __name__ == "__main__":
    unittest.main()
