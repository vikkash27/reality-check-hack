"""Experimental six-camera class policy for the participant's actual-model self-test."""

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from rc_sdk.policy import Policy

from policy.actions import format_actions
from training.playground_fit_data import frame_array
from training.transfer_fit import load, observation


class TransferPolicy(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        recipe = json.loads((root / "export.json").read_text())
        self.model = load(root / recipe["base"], recipe, root)

    def act(self, obs):
        data = {}
        for group, prefix in (("images", "images."), ("goal", "images.goal_")):
            for role in ("wrist", "left", "right"):
                raw = base64.b64decode(obs[group][role], validate=True)
                with Image.open(io.BytesIO(raw)) as image:
                    data[prefix + role] = frame_array(image)[None].copy()
        data["state"] = np.asarray(
            [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]], dtype=np.float32
        )
        sample = observation(obs, data, self.model.device)
        return format_actions(self.model.predict_action_chunk(sample)[0].cpu().tolist())
