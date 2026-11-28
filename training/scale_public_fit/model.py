"""NumPy inference for six-view goal-conditioned behaviour cloning."""

import base64
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from training.playground_fit_data import frame_array

MODES = ("flux", "rgb", "state")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def context(state, frame, family):
    state = np.asarray(state, dtype=np.float32)
    t = np.asarray(frame, dtype=np.float32).reshape(-1, 1) / 300
    route = np.eye(3, dtype=np.float32)[np.asarray(family)]
    return np.concatenate(
        [state, np.sin(state[:, :6]), np.cos(state[:, :6]), t, np.tanh(t), route],
        axis=1,
    )


def patches(images):
    # NHWC per camera -> native channel-first 1x4x4 kernel order.
    n = len(images)
    return (
        images.reshape(n, 6, 6, 4, 10, 4, 3)
        .transpose(0, 1, 2, 4, 6, 3, 5)
        .reshape(n, 6, 6, 10, 48)
    )


def infer(weights, pictures, ctx):
    mode = str(weights["mode"])
    if mode != "state":
        p = patches(pictures).astype(np.float32) / 127.5 - 1
        if mode == "flux":
            z = np.maximum(p @ weights["kernel"].T + weights["bias"], 0)
        else:
            z = p.reshape(*p.shape[:-1], 3, 16).mean(-1)
        z = z.reshape(len(p), 6, 3, 2, 5, 2, -1).mean((3, 5))
        z = np.concatenate([z[:, :3], z[:, 3:] - z[:, :3]], axis=1)
        ctx = np.concatenate([ctx, z.reshape(len(p), -1)], axis=1)
    for k in ("one", "two"):
        ctx = np.maximum(ctx @ weights[k + "_w"].T + weights[k + "_b"], 0)
    out = (ctx @ weights["out_w"].T + weights["out_b"]).reshape(-1, 6, 7)
    joints = np.tanh(out[:, :, :6]) * 0.05
    grip = 1 / (1 + np.exp(-np.clip(out[:, :, 6:], -30, 30)))
    return np.concatenate([joints, grip], axis=-1)


def image(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as im:
        rgb = frame_array(im).transpose(1, 2, 0)
    return np.asarray(Image.fromarray(rgb).resize((40, 24), Image.Resampling.BILINEAR))


class Student:
    def __init__(self, file):
        with np.load(file, allow_pickle=False) as archive:
            self.weights = dict(archive)
        self.goal = None

    def predict(self, packet):
        text = packet["instruction"].lower()
        family = 2 if "nut" in text else int("washer" in text)
        prop = packet["proprio"]
        ctx = context(
            [[*prop["joint_pos"], prop["gripper"]]], [packet["step"]], [family]
        )
        pics = None
        if str(self.weights["mode"]) != "state":
            roles = ("wrist", "left", "right")
            if self.goal is None:
                self.goal = [image(packet["goal"][r]) for r in roles]
            pics = np.array(
                [[*(image(packet["images"][r]) for r in roles), *self.goal]]
            )
        return infer(self.weights, pics, ctx)[0]
