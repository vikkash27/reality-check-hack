import json
from pathlib import Path
import sys
import tempfile
import unittest

from infra.modal.fit_rollout_worker import CAMERAS, reset_identity, rollout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rc_sdk"))


class PairedRolloutTests(unittest.TestCase):
    def test_reset_digest_covers_every_view_and_ignores_transport_id(self):
        obs = {"goal": {k: "g" for k in CAMERAS}, "images": {k: "i" for k in CAMERAS},
               "proprio": {"joint_pos": [0] * 6}, "instruction": "transfer", "step": 0, "task_id": "bolt_to_tray"}
        self.assertEqual(reset_identity(obs), reset_identity(dict(obs, episode_id="new")))
        self.assertNotEqual(reset_identity(obs), reset_identity(dict(obs, images={**obs["images"], "left": "x"})))

    def test_each_prediction_observes_the_applied_previous_command(self):
        state = [0.] * 6
        obs = {"goal": {}, "images": {}, "proprio": {"ee_pos": [0., 0., 0.]}, "instruction": "move", "step": 0, "task_id": "bolt_to_tray"}
        predicted = []
        def request(route, body):
            if route == "reset":
                return {"episode_id": "a", "observation": obs, "step": 0, "done": False,
                        "simulator_state": {"target": state.copy()}}
            self.assertEqual(body["action"]["values"][0], .05)
            self.assertEqual(body["action"]["gripper"], 1.)
            state[0] += .05
            step = body["step"] + 1
            return {"episode_id": "a", "observation": dict(obs, step=step), "step": step,
                    "simulator_state": {"target": state.copy()}, "info": {"applied": 1, "state_hash": str(step),
                    "speed_scaled": {}}, "success": False, "quality": 0., "score": 0., "doneness": 0., "done": step == 3}
        def predict(observation):
            predicted.append(observation["step"])
            return [[.2, 0., 0., 0., 0., 0., 1.3]]
        with tempfile.TemporaryDirectory() as temp:
            result = rollout(request, predict, lambda: None, 0, 3, "x", Path(temp))
            rows = [json.loads(r) for r in (Path(temp) / "x.jsonl").read_text().splitlines()]
            self.assertEqual(predicted, [0, 0, 1, 2])
            self.assertEqual(len(rows), 3)
            self.assertAlmostEqual(rows[2]["applied"][0], .05)
            self.assertEqual(result["command_wrapper_clips_by_channel"], {0: 3, 6: 3})
            self.assertEqual(result["prediction_calls"], 3)


if __name__ == "__main__":
    unittest.main()
