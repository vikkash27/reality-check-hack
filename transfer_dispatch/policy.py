"""Participant JSON adapter. Existing public-fastener requests use the frozen combined policy."""
from dataclasses import asdict

import numpy as np
from rc_sdk.policy import Policy

from combined.policy import CombinedPolicy
from hybrid.policy import hold

from .constraints.controller import ConstraintController
from .goals import parse
from .observer import ROLES, decode_views, inspect


class TransferDispatchPolicy(Policy):
    def load(self):
        self.original = CombinedPolicy()
        self.original.load()
        self.episode = None

    def _start(self, obs):
        self.episode = obs["episode_id"]
        self.instruction = obs["instruction"]
        self.goal = parse(self.instruction)
        self.controller = None
        self.reason = None
        if self.goal is None:
            return
        self.goal_wire = tuple(obs["goal"][r] for r in ROLES)
        self.history = {}
        self.expected = 0
        self.opening = float(obs["proprio"]["gripper"])
        if obs["step"] != 0:
            self.reason = "missing_reset"
            return
        try:
            self.goal_rgb = decode_views(obs["goal"])
        except ValueError:
            self.reason = "invalid_goal_images"
            return
        self.controller = ConstraintController()

    def act(self, obs):
        if obs["episode_id"] != self.episode:
            self._start(obs)
        if self.goal is None:
            fields = ("episode_id", "step", "schema_version", "instruction", "images", "goal", "proprio")
            return self.original.act({key: obs[key] for key in fields if key in obs})
        step = obs["step"]
        if self.instruction != obs["instruction"] or tuple(obs["goal"][r] for r in ROLES) != self.goal_wire:
            self.history.clear()
            self.reason = "episode_context_changed"
        if step in self.history:
            return self.history[step]
        if step != self.expected:
            self.reason = self.reason or "unexpected_step"
        if self.reason is None:
            try:
                frame = dict(instruction=self.instruction, images=decode_views(obs["images"]),
                             goal=self.goal_rgb, proprio=obs["proprio"])
            except ValueError:
                self.reason = "invalid_current_images"
            if step == 0 and self.reason is None:
                self.reason = inspect(frame, self.goal)
        if self.reason:
            response = hold(self.opening)
        else:
            rows = np.asarray(self.controller.act(frame))
            if rows.ndim != 2 or not 1 <= len(rows) <= 16 or rows.shape[1] != 7 or not np.isfinite(rows).all():
                raise ValueError("Invalid relocation command")
            response = {"type":"action_chunk","actions":[
                {"type":"joint_delta","values":row[:6].tolist(),"gripper":float(row[6])} for row in rows
            ]}
        self.opening = response["actions"][-1]["gripper"]
        self.expected = step + len(response["actions"])
        self.history[step] = response
        return response

    def diagnostics(self):
        if self.goal is None:
            return self.original.diagnostics()
        return {"route":"colour_relocation","goal":asdict(self.goal),"stage":"hold" if self.reason else self.controller.stage,
                "reason":self.reason}
