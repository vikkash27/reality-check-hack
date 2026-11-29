"""Participant entrypoint for the exported hybrid candidate."""
import json
import os
from pathlib import Path

from rc_sdk.policy import Policy

from .planner import Plan, Skill, parse_plan, plan_instruction


_EXECUTABLE = {
    Skill.BOLT_TRAY: "Put the bolt in the tray.",
    Skill.WASHER_TRAY: "Put the washer in the tray.",
}
_CAMERAS = ("wrist", "left", "right")


def hold(gripper):
    action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": gripper}
    return {"type": "action_chunk", "actions": [action] * 16}


class HybridPolicy(Policy):
    def load(self):
        # The release exporter installs these original controller modules next
        # to the hybrid package. Its strict calibration loader defaults to /weights.
        from washer import WasherTray
        self.executor = WasherTray()
        self.executor.load()
        self.replay = None
        replay_path = os.environ.get("RC_HYBRID_PLAN_REPLAY")
        if replay_path:
            path = Path(replay_path)
            if not path.is_absolute():
                raise ValueError("RC_HYBRID_PLAN_REPLAY must be absolute")
            self.replay = json.loads(path.read_text())
            if not isinstance(self.replay, dict):
                raise ValueError("replay must map exact instructions to plan objects")
        self.episode = None

    def _select(self, instruction):
        reference = plan_instruction(instruction)
        if self.replay is None:
            return reference, None
        if instruction not in self.replay:
            return Plan(), "missing_replay_instruction"
        try:
            proposed = parse_plan(self.replay[instruction])
        except ValueError:
            return Plan(), "invalid_replay_plan"
        if not proposed.skills:
            return proposed, "planner_abstained"
        if set(proposed.skills) != set(reference.skills):
            return proposed, "instruction_plan_mismatch"
        return proposed, None

    def _start(self, obs, goal):
        self.episode = obs["episode_id"]
        self.instruction = obs["instruction"]
        self.goal = goal
        self.responses = {}
        self.next_step = obs["step"]
        self.gripper = float(obs["proprio"]["gripper"])
        self.plan, self.reason = self._select(self.instruction)
        if not self.reason:
            if not self.plan.skills:
                self.reason = "unrecognised_instruction"
            elif any(skill not in _EXECUTABLE for skill in self.plan.skills):
                self.reason = "executor_unavailable"
            elif obs["step"] != 0:
                self.reason = "missing_episode_start"
        self.stage = "hold" if self.reason else "detect"
        self.grasp_observed = False
        self.release_observed = False

    def act(self, obs):
        goal = tuple(obs["goal"][role] for role in _CAMERAS)
        if self.episode != obs["episode_id"]:
            self._start(obs, goal)
        step = obs["step"]
        if self.instruction != obs["instruction"] or self.goal != goal:
            # Public goals and instructions are fixed during a repetition.
            # Issuing movement for a stale target or resetting to HOME mid-motion
            # would invalidate the executor's commanded joint target.
            self.reason = "episode_context_changed"
            self.stage = "hold"
            self.responses.clear()
        if step in self.responses:
            return self.responses[step]
        if step != self.next_step and self.reason is None:
            self.reason = "unexpected_step"
            self.stage = "hold"
        if self.reason:
            response = hold(self.gripper)
        else:
            skill, = self.plan.skills
            # Pass only public wire fields. The skill receives a canonical
            # instruction after the requested object and seat have been checked.
            public = {key: obs[key] for key in ("episode_id", "step", "images", "goal", "proprio")}
            public["instruction"] = _EXECUTABLE[skill]
            response = self.executor.act(public)
            self.stage = self.executor.stage
            if self.stage == "transfer":
                # Both controllers only transition from lift to transfer on
                # measured gripper occupancy after reaching the lift waypoint.
                self.grasp_observed = True
            if (self.grasp_observed and self.stage in {"release", "open", "retreat", "finished", "missing"}
                    and self.gripper == 1.0 and obs["proprio"]["gripper"] > .8):
                self.release_observed = True
        self.responses[step] = response
        self.gripper = float(response["actions"][-1]["gripper"])
        self.next_step = step + len(response["actions"])
        return response

    def diagnostics(self):
        reason = self.reason
        if reason is None:
            reason = {"missing": "target_missing_or_retries_exhausted",
                      "finished": "placement_unverified"}.get(self.stage)
        return {
            "plan_source": "recorded" if self.replay is not None else "rules",
            "plan": self.plan.as_dict(), "stage": self.stage, "reason": reason,
            "grasp_observed": self.grasp_observed, "release_observed": self.release_observed,
        }
