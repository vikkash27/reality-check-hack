"""Deployable entrant using only instruction, three current/goal RGBs and proprio."""

from __future__ import annotations

import json

import numpy as np
from combined.policy import CombinedPolicy
from fixture.bolt_identity import IdentityBoltSkill
from fixture.clearance import ClearanceBoltSkill
from hybrid.policy import hold
from kinematics import HOME
from transfer_dispatch.policy import TransferDispatchPolicy

from .safety import guard


class ReacquireBolt(ClearanceBoltSkill, IdentityBoltSkill):
    """Preserve the incumbent skills while allowing a measured local regrasp fix."""

    def observe_part(self, obs):
        if self.stage == "reobserve":
            from .reacquire import reacquire_m16

            candidate = reacquire_m16(obs, self.target)
            if candidate is not None:
                self.laydown_heading = self.heading
                return candidate
        return super().observe_part(obs)


class GroundedPolicy(CombinedPolicy):
    def _bolt_skill(self):
        protect = any(
            s["skill"] == "nut_to_pocket" and s["done"] for s in self.finished
        )
        return ReacquireBolt(protect_pocket=protect)


class ModularScriptedPolicy(TransferDispatchPolicy):
    def load(self):
        import washer

        # An open finger spans beyond the tray: clear the115mmblock before opening.
        washer.HEIGHTS.update(release=0.220, open=0.220, retreat=0.245)
        self.original = GroundedPolicy()
        self.original.load()
        self.episode = None
        self.safe_episode = None
        self.safe_history = {}
        self.safe_command = HOME.copy()
        self.safety_modified = 0
        self.policy_error = None
        self.last_log = None

    def _synchronize(self, target):
        pending = [self]
        seen = set()
        while pending:
            node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            value = getattr(node, "command", None)
            if isinstance(value, np.ndarray) and value.shape == (6,):
                node.command = target.copy()
            for key in ("original", "baseline", "executor", "active", "bolt", "washer"):
                child = getattr(node, key, None)
                if child is not None and not isinstance(child, (str, bool, float, int)):
                    pending.append(child)

    def act(self, obs):
        if self.safe_episode != obs["episode_id"]:
            self.safe_episode = obs["episode_id"]
            self.safe_history = {}
            self.safe_command = HOME.copy()
            self.safety_modified = 0
            self.policy_error = None
            self.last_log = None
        step = obs["step"]
        if step in self.safe_history:
            return self.safe_history[step]
        try:
            proposal = super().act(obs)
            response, target, modified = guard(proposal, self.safe_command)
            self.safe_command = target
            self.safety_modified += modified
            if modified:
                self._synchronize(target)
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
            self.policy_error = f"{type(exc).__name__}: {exc}"
            response = hold(float(obs["proprio"]["gripper"]))
        self.safe_history[step] = response
        diagnostic = self.diagnostics()
        signature = json.dumps(diagnostic, sort_keys=True, default=str)
        if signature != self.last_log:
            print(
                json.dumps({"step": step, "diagnostics": diagnostic}, default=str),
                flush=True,
            )
            self.last_log = signature
        return response

    def diagnostics(self):
        result = super().diagnostics()
        return dict(
            result,
            safety_modified_steps=self.safety_modified,
            policy_error=self.policy_error,
        )
