"""Direct action regression from six views, retained reset images, text and state."""
import base64
from hashlib import blake2s, sha256
import io
import json
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image
from rc_sdk.policy import Policy

VIEWS = ("wrist", "left", "right")
HORIZON = 4


def image_features(views):
    """Retain the location of colour and within-cell edges at two resolutions."""
    a = np.asarray(views, np.float32) / 255
    coarse = a.reshape(len(a), 3, 6, 4, 10, 4, 3).mean((3, 5))
    fine = a.reshape(len(a), 3, 12, 2, 20, 2, 3).mean((3, 5))
    local = fine - coarse.repeat(2, axis=2).repeat(2, axis=3)
    # Fine luminance preserves boundaries that disappear under RGB averaging.
    edge = local.mean(-1)
    return np.concatenate([coarse.reshape(len(a), -1), edge.reshape(len(a), -1)], axis=1)


def words(instruction):
    result = np.zeros(128, np.float32)
    parts = re.findall(r"[a-z0-9]+", instruction.lower())
    for term in parts + [a + " " + b for a, b in zip(parts, parts[1:])]:
        h = int.from_bytes(blake2s(term.encode(), digest_size=4).digest(), "little")
        result[h % len(result)] += 1 if h >> 31 else -1
    return result / max(1, np.linalg.norm(result))


def visual_input(now, goal, reset):
    return np.concatenate([now, goal - now, reset - now], axis=1)


def decode(wire):
    with Image.open(io.BytesIO(base64.b64decode(wire, validate=True))) as im:
        im = im.convert("RGB").resize((192, 108), Image.Resampling.BILINEAR)
        return np.asarray(im.resize((40, 24), Image.Resampling.BILINEAR))


class SpatialPolicy(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        cfg = json.loads((root / "config.json").read_text())
        weights = root / "weights.npz"
        if cfg["format"] != "spatial-motion-v1" or sha256(weights.read_bytes()).hexdigest() != cfg["sha256"]:
            raise ValueError("Invalid spatial action checkpoint")
        with np.load(weights, allow_pickle=False) as archive:
            self.w = dict(archive)
        self.episode = None
        self.reset_views = None
        self.goal_views = None

    def act(self, obs):
        now = image_features([[decode(obs["images"][v]) for v in VIEWS]])
        if self.episode != obs["episode_id"] or obs["step"] == 0:
            self.reset_views = now.copy()
            self.goal_views = image_features([[decode(obs["goal"][v]) for v in VIEWS]])
            self.episode = obs["episode_id"]
        visual = visual_input(now, self.goal_views, self.reset_views)
        visual = np.clip((visual - self.w["vm"]) / self.w["vs"], -8, 8)
        proprio = obs["proprio"]
        state = (np.array([[*proprio["joint_pos"], proprio["gripper"]]], np.float32)
                 - self.w["sm"]) / self.w["ss"]
        def linear(x, name):
            return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]
        image_embedding = np.maximum(linear(visual, "vision"), 0)
        x = np.concatenate((image_embedding, state, words(obs["instruction"])[None]), axis=1)
        x = np.maximum(linear(x, "fuse"), 0)
        x = np.maximum(linear(x, "hidden"), 0)
        raw = linear(x, "action").reshape(HORIZON, 7)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite model action")
        rows = np.tanh(raw[:, :6]) * .05
        grip = 1 / (1 + np.exp(-np.clip(raw[:, 6], -30, 30)))
        return dict(type="action_chunk", actions=[
            dict(type="joint_delta", values=q.tolist(), gripper=float(g)) for q, g in zip(rows, grip)])
