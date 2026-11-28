"""Actual adapted standalone SmolVLA for the organiser's self-test."""

import os
from pathlib import Path

import torch
from rc_sdk.policy import Policy

from .model import packet_input, predict, restore


class Participant(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.model, self.stats = restore(
            root, root / "adapted", "cuda" if torch.cuda.is_available() else "cpu"
        )

    def act(self, obs):
        rows = predict(self.model, *packet_input(obs), self.stats)[:6]
        return {
            "type": "action_chunk",
            "actions": [
                {
                    "type": "joint_delta",
                    "values": r[:6].tolist(),
                    "gripper": float(r[6]),
                }
                for r in rows
            ],
        }
