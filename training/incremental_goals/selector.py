"""Source ranking at episode reset. Only public packet fields enter the selector."""
import base64
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np

MODEL_SHA = ""
STEM = "2b61b68bcea9488143d617a30617f063cbd9c795b740acb08a0410be639a5935"


@lru_cache(maxsize=2)
def stem(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != STEM:
        raise ValueError("unexpected KinoVAE patch projection")
    tensors = json.loads(data)["tensors"]

    def bf16(key):
        raw = base64.b64decode(tensors["model.encoder.patch_embed.proj." + key]["data"])
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")

    return bf16("weight").reshape(256, 48), bf16("bias")


def encode_crop(image, candidate, weights):
    # Native 1x4x4 receptive fields over a 24x24 RGB candidate crop.
    x, y = np.rint(candidate.pixels.mean(0)).astype(int)
    crop = cv2.getRectSubPix(image, (24, 24), (float(x), float(y)))[:, :, ::-1]
    patches = crop.reshape(6, 4, 6, 4, 3).transpose(0, 2, 4, 1, 3).reshape(36, 48)
    w, b = weights
    return np.maximum((patches.astype(np.float32) / 127.5 - 1) @ w.T + b, 0).mean(0)


def features(obs, selector, candidates, weights):
    from vision import decode
    cur, goal = [decode(obs[side]["right"]) for side in ("images", "goal")]
    size = int(selector[1:])
    rows = []
    for c in candidates:
        before = encode_crop(cur, c, weights)
        delta = before - encode_crop(goal, c, weights)
        rows.append(np.r_[c.changed, c.left_support, c.error_px / 4, float(c.kind == "nut"),
                          abs(c.size-size) / 12, c.length * 10, before, delta])
    return np.asarray(rows, dtype=np.float64)


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_SHA:
        return None  # Explicit RGB comparator.
    path = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "selector.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("source ranker checksum mismatch")
    return json.loads(raw)


def select(obs, selector, inventory):
    if not inventory:
        return None
    model = load_model()
    if model is None:
        scores = [c.changed + .15*c.left_support - .015*abs(c.size-int(selector[1:]))
                  for c in inventory]
    else:
        x = features(obs, selector, inventory, stem(Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "stem.json"))
        scores = x @ np.asarray(model["coef"])
    c = inventory[int(np.argmax(scores))]
    # Require observed disappearance before dispatch; geometry sets the grasp
    # pose, while the explicit task size sets the pocket destination.
    if c.changed < .30:
        return None
    return replace(c, kind="nut", size=int(selector[1:]))
