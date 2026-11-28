"""Participant entry point for the fixed 300-fit phase-qualified experiment."""

from copy import deepcopy
from threading import RLock

import numpy as np

from training.scale_public_fit.participant import ScalePolicy
from training.scale_public_fit.phase_locked import PhaseLockedCorrection


class PhaseLockedPolicy(ScalePolicy):
    def load(self):
        super().load()
        self.controller = PhaseLockedCorrection()
        self.responses = {}
        self.lock = RLock()

    def act(self, packet):
        with self.lock:
            episode = packet["episode_id"]
            if episode != self.episode:
                self.student.goal = None
                self.controller = PhaseLockedCorrection()
                self.responses = {}
                self.episode = episode
            step = packet["step"]
            if step in self.responses:
                return deepcopy(self.responses[step])
            prediction = self.student.predict(packet)
            response = self.executor.act(packet)
            actions = response.get("actions", [response])
            base = np.array([[*action["values"], action["gripper"]] for action in actions])
            if not np.isfinite(base).all():
                raise ValueError("nonfinite executor action")
            base[:, :6] = np.clip(base[:, :6], -0.05, 0.05)
            base[:, 6] = np.clip(base[:, 6], 0, 1)
            phase = str(self.executor.diagnostics().get("stage", "unknown"))
            rows = self.controller(base, prediction, "flux", packet["proprio"]["gripper"],
                                   phase, packet["proprio"])
            result = dict(type="action_chunk", actions=[
                dict(type="joint_delta", values=row[:6].tolist(), gripper=float(row[6]))
                for row in rows
            ])
            self.responses[step] = result
            return deepcopy(result)

    def diagnostics(self):
        return dict(self.executor.diagnostics(), learned_control=self.controller.diagnostics.copy())
