"""Frozen visual intent encoder plus an applied-action-trained seven-channel head."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from actor import LearnedActor, dense, patches, points, poly, read_pixels, state_features, token, wrist_basis


def motion_basis(error, knots):
    radius = float(np.max(np.abs(error)))
    # Interpolate trainable directional response matrices at neighbouring radii.
    # At the origin there is no direction, hence the zero feature vector.
    upper = min(int(np.searchsorted(knots, radius, side="right")), len(knots)-1)
    lower = max(0, upper-1)
    blend = np.clip((radius-knots[lower]) / (knots[upper]-knots[lower]), 0., 1.)
    basis = np.zeros((len(knots), 6))
    direction = error / max(radius, 1e-10)
    basis[lower] = direction * (1-blend)
    basis[upper] = direction * blend
    basis[0] = 0.
    return basis[1:].ravel()


class DirectActor(LearnedActor):
    def load(self):
        super().load()
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        cfg = json.loads((root / "config.json").read_text())
        head = root / "direct.npz"
        if cfg["direct_sha256"] != sha256(head.read_bytes()).hexdigest():
            raise ValueError("Action head checksum mismatch")
        with np.load(head, allow_pickle=False) as archive:
            self.head = dict(archive)

    def act(self, obs):
        step, a = obs["step"], self.a
        key = (obs["episode_id"],step)
        if self.last == key:
            return self.packet
        proprio = obs["proprio"]
        state = np.r_[proprio["joint_pos"],proprio["gripper"],proprio["ee_pos"]]
        if self.episode != key[0] or step == 0:
            self.episode = key[0]
            self.mode, self.age = len(a["joint"])-1, 0
            self.command = state[:6].copy()
            uv = points(patches(read_pixels(obs)),a)
            self.xy = np.stack([wrist_basis(uv[0,j]) @ a["wrist_map"][j] for j in range(2)]).ravel()
        heads = poly(self.xy) @ a["joint"]
        features = state_features(heads,self.mode,self.age,step,state,self.command,heads[self.mode],token(obs["instruction"]))
        mode = int(np.argmax(dense(a,features,"trans")))
        self.age = self.age+6 if mode == self.mode else 6
        self.mode = mode
        endpoint = heads[mode]
        x = motion_basis(endpoint[:6] - self.command, self.head["knots"])
        raw = x @ self.head["joint"]
        raw_grip = np.array([1.,endpoint[6]]) @ self.head["grip"]
        if not np.isfinite(raw).all() or not np.isfinite(raw_grip):
            raise ValueError("Nonfinite learned action")
        delta, grip = np.clip(raw, -.05, .05), float(np.clip(raw_grip, 0, 1))
        self.command += 6*delta
        self.packet = {"type":"action_chunk","actions":[
            {"type":"joint_delta","values":delta.tolist(),"gripper":grip} for _ in range(6)]}
        self.last = key
        return self.packet
