"""Offline participant adapter for an experimental direct action checkpoint."""
import base64
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from rc_sdk.policy import Policy
from .model import load_policy


def six_views(obs):
    views = []
    for field in ("images", "goal"):
        for camera in ("wrist", "left", "right"):
            with Image.open(io.BytesIO(base64.b64decode(obs[field][camera], validate=True))) as picture:
                image = picture.convert("RGB").resize((192, 108), Image.Resampling.BILINEAR)
                views.append(np.asarray(image.resize((40, 24), Image.Resampling.BILINEAR)))
    return np.stack(views)


class PurePolicy(Policy):
    def load(self):
        self.model = load_policy(Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "model.pt",
                                 "cuda" if torch.cuda.is_available() else "cpu")

    def act(self, obs):
        state = [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]]
        rows = self.model.act(six_views(obs), obs["instruction"], state)
        return {"type": "action_chunk", "chunk_len": len(rows),
                "actions": [{"type": "joint_delta", "values": r[:6].tolist(), "gripper": float(r[6])}
                            for r in rows]}
