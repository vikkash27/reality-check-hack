"""Offline skill handovers using the commanded target from the preceding chunk."""
from collections import deque

import numpy as np
from rc_sdk.policy import Policy


def _components():
    # The candidate export preserves the baseline controller and its dependencies.
    from hybrid.planner import plan_instruction
    from hybrid.policy import HybridPolicy, hold
    from kinematics import HOME
    return plan_instruction, HybridPolicy, hold, HOME


class FixturePolicy(Policy):
    def __init__(self, isolated_skill=None, fixture_order="instruction"):
        if fixture_order not in ("instruction", "nut-first", "bolt-first"):
            raise ValueError(f"Unknown fixture order {fixture_order!r}")
        self.fixture_order = fixture_order
        self.isolated_skill = isolated_skill
        self.episode = None

    def load(self):
        plan, baseline, self.hold, self.home = _components()
        self.parse = plan
        self.baseline = baseline()
        self.baseline.load()

    def _start(self, obs):
        self.episode = obs["episode_id"]
        self.instruction = obs["instruction"]
        self.goal = tuple(obs["goal"][role] for role in ("wrist", "left", "right"))
        skills = [s.value for s in self.parse(self.instruction).skills]
        self.fixture = {"nut_to_pocket", "smaller_bolt_to_hole"} == set(skills)
        # Debug-only ablation for the public fixture whose two goals are unordered.
        if self.fixture and self.fixture_order != "instruction":
            skills = ["nut_to_pocket", "smaller_bolt_to_hole"]
            if self.fixture_order == "bolt-first":
                skills.reverse()
        self.pending = deque([self.isolated_skill] if self.isolated_skill else skills)
        self.active = None
        self.active_name = None
        self.command = np.array(self.home, dtype=float)
        self.opening = float(obs["proprio"]["gripper"])
        self.expected = 0
        self.history = {}
        self.finished = []
        self.reason = None
        self.stage = "start"

    def _activate(self, obs):
        self.active_name = self.pending.popleft()
        if self.active_name == "nut_to_pocket":
            from .nut import NutSkill
            self.active = NutSkill()
        else:
            self.active = self._bolt_skill()
        self.active.reset(obs, self.command.copy())

    def _bolt_skill(self):
        from .bolt import BoltSkill
        return BoltSkill()

    def _advance(self, obs):
        if self.active and (self.active.done or self.active.failed):
            self.finished.append({"skill": self.active_name, "step": obs["step"],
                                  "stage": self.active.stage, "reason": self.active.reason,
                                  "done": self.active.done})
            self.active = None
        if self.active is None and self.pending:
            self._activate(obs)
        if self.active is None:
            self.stage = "await_score"
            return self.hold(self.opening)
        result = self.active.act(obs)
        self.stage = f"{self.active_name}/{self.active.stage}"
        return result

    def act(self, obs):
        if self.episode != obs["episode_id"]:
            self._start(obs)
        if not self.fixture:
            return self.baseline.act(obs)
        step = obs["step"]
        if self.instruction != obs["instruction"] or self.goal != tuple(obs["goal"][role] for role in ("wrist","left","right")):
            self.reason = "episode_context_changed"
            return self.hold(self.opening)
        if step in self.history:
            return self.history[step]
        if step != self.expected:
            self.reason = "unexpected_step"
        if self.reason:
            return self.hold(self.opening)
        result = self._advance(obs)
        actions = result["actions"] if result["type"] == "action_chunk" else [result]
        # The organiser can clamp the increment and the target independently.
        from challenger import JOINT_LIMITS
        for action in actions:
            delta = np.asarray(action["values"])
            if delta.shape != (6,) or not np.isfinite(delta).all():
                raise ValueError("Fixture skill produced an invalid joint delta")
            self.command = np.clip(self.command + np.clip(delta, -.05, .05), -JOINT_LIMITS, JOINT_LIMITS)
            self.opening = float(action["gripper"])
        self.history[step] = result
        self.expected = step + len(actions)
        return result

    def diagnostics(self):
        if not self.fixture:
            return self.baseline.diagnostics()
        return {"stage": self.stage, "reason": self.reason, "finished": self.finished.copy()}
