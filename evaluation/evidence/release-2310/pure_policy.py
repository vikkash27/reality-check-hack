"""From-scratch image, text and state action policy, exported as numeric arrays."""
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
TEXT_BINS = 192
INPUTS = 6 * 6 * 10 * 3 + 7 + TEXT_BINS
HORIZON = 4
JOINT_CAP = .018


def text_input(instruction):
    words = re.findall(r"[a-z0-9]+", instruction.lower())
    terms = words + [left + " " + right for left, right in zip(words, words[1:])]
    vector = np.zeros(TEXT_BINS, np.float32)
    for word in terms:
        key = int.from_bytes(blake2s(word.encode(), digest_size=4, person=b"rcpv1").digest(), "little")
        vector[key % TEXT_BINS] += 1 if key >> 31 else -1
    return vector / max(1., np.linalg.norm(vector))


def features(images, state, text):
    n = len(images)
    pixels = np.asarray(images, dtype=np.float32).reshape(n, 6, 6, 4, 10, 4, 3).mean((3, 5))
    pixels = pixels / 127.5 - 1
    pixels[:, 3:] -= pixels[:, :3]
    state = np.asarray(state, dtype=np.float32) / np.array([np.pi] * 6 + [1.], np.float32)
    return np.concatenate((pixels.reshape(n, -1), state,
                           np.broadcast_to(text_input(text), (n, TEXT_BINS))), axis=1)


def resized(image):
    return np.asarray(image.convert("RGB").resize((192, 108), Image.Resampling.BILINEAR)
                      .resize((40, 24), Image.Resampling.BILINEAR))


def wire_image(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        return resized(image)


class PurePolicy(Policy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        config = json.loads((root / "config.json").read_text())
        path = root / "policy.npz"
        if (config["format"] != "scratch-action-v1" or config["inputs"] != INPUTS
                or config["horizon"] != HORIZON or config["joint_cap_rad"] != JOINT_CAP
                or sha256(path.read_bytes()).hexdigest() != config["sha256"]):
            raise ValueError("Invalid scratch policy checkpoint")
        with np.load(path, allow_pickle=False) as values:
            self.layers = [(values[f"{i}_weight"], values[f"{i}_bias"]) for i in range(3)]
        expected = ((160, INPUTS), (96, 160), (HORIZON * 7, 96))
        if any(weight.shape != shape or bias.shape != (shape[0],)
               or not np.isfinite(weight).all() or not np.isfinite(bias).all()
               for (weight, bias), shape in zip(self.layers, expected)):
            raise ValueError("Scratch policy tensor shape or value mismatch")
        self.episode = None
        self.cache = {}

    def act(self, obs):
        if obs["episode_id"] != self.episode:
            self.episode = obs["episode_id"]
            self.cache.clear()
        step = obs["step"]
        if step in self.cache:
            return self.cache[step]
        pixels = np.asarray([[wire_image(obs[phase][view])
                              for phase in ("images", "goal") for view in VIEWS]])
        state = obs["proprio"]
        x = features(pixels, [[*state["joint_pos"], state["gripper"]]], obs["instruction"])
        for weight, bias in self.layers[:-1]:
            x = np.maximum(x @ weight.T + bias, 0)
        weight, bias = self.layers[-1]
        rows = (x @ weight.T + bias).reshape(HORIZON, 7)
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite learned actions")
        joint = np.clip(np.tanh(rows[:, :6]) * .05, -JOINT_CAP, JOINT_CAP)
        gripper = 1 / (1 + np.exp(-np.clip(rows[:, 6], -30., 30.)))
        packet = dict(type="action_chunk", actions=[
            dict(type="joint_delta", values=values.tolist(), gripper=float(grip))
            for values, grip in zip(joint, gripper)
        ])
        self.cache[step] = packet
        return packet

    def diagnostics(self):
        return {"stage": "learned"}
