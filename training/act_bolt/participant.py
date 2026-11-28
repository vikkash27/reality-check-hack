"""Participant for the single-task standalone bolt checkpoint."""

import os
from pathlib import Path

import torch
from rc_sdk.policy import Policy

from .model import restore, sample
from .spec import EXECUTE


class Participant(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.model, self.inputs = restore(
            root, "cuda" if torch.cuda.is_available() else "cpu"
        )

    def act(self, obs):
        rgb, state = sample(obs)
        batch = self.inputs.batch(
            torch.from_numpy(rgb[None]), torch.from_numpy(state[None])
        )
        rows = self.inputs.predict(self.model, batch)[0, :EXECUTE].cpu().tolist()
        return {
            "type": "action_chunk",
            "actions": [
                {"type": "joint_delta", "values": row[:6], "gripper": row[6]}
                for row in rows
            ],
        }
