import json
import unittest
from unittest.mock import MagicMock, patch

from .hybrid import RemotePickup


class BridgeTest(unittest.TestCase):
    def setUp(self):
        cfg = {
            "url": "https://example.invalid",
            "token": "synthetic",
            "model_sha256": "f" * 64,
        }
        with patch(
            "evaluation.challengers.act_bolt.hybrid.bridge_config", return_value=cfg
        ):
            self.client = RemotePickup("zero")
        self.connection = MagicMock()
        self.client.connection = self.connection
        self.reply = {
            "action": {
                "type": "action_chunk",
                "actions": [{"type": "joint_delta", "values": [0] * 6, "gripper": 1}]
                * 4,
            },
            "inference_s": 0.002,
            "model_sha256": "f" * 64,
        }
        self.obs = {
            "episode_id": "private",
            "images": {"right": "a", "left": "b", "wrist": "c"},
            "goal": {"right": "d"},
            "proprio": {"joint_pos": [0] * 6, "gripper": 1, "ee_pos": [0] * 3},
        }

    def set_response(self, **updates):
        response = self.connection.getresponse.return_value
        response.read.return_value = json.dumps(dict(self.reply, **updates)).encode()
        response.status = 200

    def test_only_public_prediction_inputs_and_ablation_mode(self):
        self.set_response()
        self.assertEqual(self.client.act(self.obs), self.reply["action"])
        method, path, body, _headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/act"))
        self.assertEqual(set(json.loads(body)), {"images", "proprio", "variant"})
        self.assertEqual(set(json.loads(body)["proprio"]), {"joint_pos", "gripper"})
        self.assertEqual(json.loads(body)["variant"], "zero")
        self.assertEqual(self.client.last_timing["gpu_inference_s"], 0.002)

    def test_refuses_changed_weights_or_malformed_chunks(self):
        self.set_response(model_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.client.act(self.obs)
        self.set_response(action={"type": "action_chunk", "actions": []})
        with self.assertRaisesRegex(ValueError, "four"):
            self.client.act(self.obs)
