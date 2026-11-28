"""Scale-fitted participant used by the local actual-model self-test and paired runner."""

import os
from pathlib import Path

import numpy as np
from rc_sdk.policy import Policy

from training.scale_public_fit.model import Student


def commands(base, student, arm, opening):
    if arm == "standalone":
        return student
    if arm == "shadow":
        return base
    if arm == "zero":
        student = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, opening], (6, 1))
    out = 0.8 * base + 0.2 * student[np.minimum(np.arange(len(base)), 5)]
    if not np.isfinite(out).all():
        raise ValueError("nonfinite action")
    return out


class ScalePolicy(Policy):
    def load(self):
        from transfer_dispatch.policy import TransferDispatchPolicy

        self.executor = TransferDispatchPolicy()
        self.executor.load()
        self.student = Student(
            Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "flux.npz"
        )
        self.episode = None

    def act(self, packet):
        if packet["episode_id"] != self.episode:
            self.student.goal = None
            self.episode = packet["episode_id"]
        pred = self.student.predict(packet)
        response = self.executor.act(packet)
        actions = response.get("actions", [response])
        base = np.array([[*a["values"], a["gripper"]] for a in actions])
        if not np.isfinite(base).all():
            raise ValueError("nonfinite executor action")
        base[:, :6] = np.clip(base[:, :6], -0.05, 0.05)
        base[:, 6] = np.clip(base[:, 6], 0, 1)
        rows = commands(base, pred, "flux", packet["proprio"]["gripper"])
        return {
            "type": "action_chunk",
            "actions": [
                dict(type="joint_delta", values=r[:6].tolist(), gripper=float(r[6]))
                for r in rows
            ],
        }
