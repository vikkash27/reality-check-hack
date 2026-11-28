"""Participant SDK adapter for the from-scratch spatial policy."""
import base64
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from rc_sdk.policy import Policy

from .model import load_policy


def decode_images(observation):
    images = []
    for field in ("images", "goal"):
        for name in ("wrist", "left", "right"):
            data = base64.b64decode(observation[field][name], validate=True)
            with Image.open(io.BytesIO(data)) as source:
                images.append(np.asarray(source.convert("RGB").resize((96, 54), Image.Resampling.BILINEAR)))
    return np.stack(images)


class SpatialParticipant(Policy):
    def load(self):
        path = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "model.pt"
        self.model = load_policy(path, "cuda" if torch.cuda.is_available() else "cpu")

    def act(self, obs):
        q = [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]]
        rows = self.model.act(decode_images(obs), obs["instruction"], q)
        return {"type": "action_chunk", "chunk_len": len(rows), "actions": [
            {"type": "joint_delta", "values": row[:6].tolist(), "gripper": float(row[6])} for row in rows]}
