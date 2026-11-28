import base64
import os
from pathlib import Path

import torch
from evaluation.challengers.act_bolt.participant import PickupAndTransport
from parameters import load_parameters

from .encoder import SpatialEncoder
from .model import restore
from .spec import ROLES


class Pickup:
    def __init__(self, root):
        self.net, self.inputs = restore(root)
        self.encoder = SpatialEncoder(root)

    @torch.inference_mode()
    def act(self, obs):
        maps = self.encoder.batch([base64.b64decode(obs["images"][r]) for r in ROLES])
        state = torch.tensor(
            [[*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]]],
            dtype=torch.float32,
        )
        return self.commands(maps, state)

    def commands(self, maps, state):
        batch = self.inputs.batch(maps[None], state)
        rows = self.inputs.predict(self.net, batch)[0, :4].cpu().tolist()
        return {
            "type": "action_chunk",
            "actions": [
                {"type": "joint_delta", "values": r[:6], "gripper": r[6]} for r in rows
            ],
        }


class Participant(PickupAndTransport):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.configure(Pickup(root), load_parameters(root / "geometry").goal_arm_q)
