"""Guarded execution with one fresh view and a simulator-step localization deadline."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from time import monotonic

import numpy as np
from hybrid.planner import plan_instruction
from kinematics import TABLE_Z, arm, servo
from transfer_dispatch.policy import TransferDispatchPolicy

from .bounded_motion import guard_chunk
from .generic_policy import TrainedGenericPolicy
from .generic_skills import GenericSkill
from .goal_assignment import _localize

LOCALIZATION_STEPS = 15
JUMP_M = 0.05
CONSISTENT_M = 0.025
PICKUP_PHASES = {
    "localize",
    "detect",
    "observe",
    "approach",
    "descend",
    "head_approach",
    "head_descend",
    "align_pick",
}
WIRE = (
    "episode_id",
    "schema_version",
    "step",
    "instruction",
    "images",
    "goal",
    "proprio",
)


def ordinary_request(instruction):
    skills = [skill.value for skill in plan_instruction(instruction).skills]
    return skills in (["bolt_to_tray"], ["washer_to_tray"]) or (
        len(skills) == 2 and set(skills) == {"smaller_bolt_to_hole", "nut_to_pocket"}
    )


def reachable(xyz):
    point = np.asarray(xyz, dtype=float)
    return (
        point.shape == (3,)
        and np.isfinite(point).all()
        and -0.49 <= point[0] <= 0.94
        and -0.59 <= point[1] <= 0.44
        and TABLE_Z - 0.001 <= point[2] <= 1.2
        and np.linalg.norm(point - [0, 0, 0.1807]) <= 1.35
    )


def stable(first, second):
    return (
        first is not None
        and second is not None
        and np.linalg.norm(first - second) <= CONSISTENT_M
    )


def localization_has_no_motion(result, phase):
    if result is None:
        return True
    if phase not in {"localize", "detect", "observe"}:
        return False
    rows = result.get("actions", [result])
    return not any(any(abs(v) > 1e-8 for v in row["values"]) for row in rows)


class BoundedPolicy(TrainedGenericPolicy):
    def load(self):
        super().load()
        self.archived = TransferDispatchPolicy()
        self.archived.load()

    def _reset(self, episode):
        super()._reset(episode)
        self.route = None
        self.legacy_origin = None
        self.legacy_tick = 0
        self.localizing_since = None
        self.pending = None
        self.targets = {}
        self.recovery_count = 0
        self.fallback_count = 0
        self.last_guard = None
        self.last_phase = "start"
        self.view_index = 0
        self.learned_passes = 0
        self.last_report = None

    def _view_motion(self, obs):
        q = self.command.copy()
        pos, rotation, _ = arm(q)
        # Move the camera laterally and slightly up; preserve grip even on a loaded retry.
        offsets = ((0.0, 0.028), (0.022, 0.0), (0.0, -0.028), (-0.022, 0.0))
        dx, dy = offsets[self.view_index % len(offsets)]
        self.view_index += 1
        goal = pos + np.array([dx, dy, min(0.016, max(0.0, 0.23 - pos[2]))])
        heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        actions = []
        for _ in range(2):
            dq = np.clip(servo(q, goal, heading) * 0.35, -0.01, 0.01)
            actions.append(
                {"type": "joint_delta", "values": dq.tolist(), "gripper": self.grip}
            )
            q += dq
        return {"type": "action_chunk", "actions": actions}

    def _scan(self, obs, reason):
        # Dispatch recovery from act(), once the enclosing plan has returned.
        self.reason = reason
        self.last_phase = "localize"

    def _archive_leaf(self):
        policy = self.archived.original
        if getattr(policy, "fixture", False):
            return getattr(policy, "active", None)
        return getattr(policy.baseline.executor, "active", None)

    def _start_archive(self, obs):
        # Some archived planners require step zero at startup. Their clock is
        # relative to activation; the localization deadline uses the real wire step.
        self.legacy_origin = obs["step"]
        self.legacy_tick = 0
        relative = dict(obs, step=0)
        if self.legacy_origin == 0:
            return  # Ordinary starts run through every original 7536371 entry point.
        self.archived._start(relative)
        if self.archived.goal is None:
            policy = self.archived.original
            policy._start(relative)
            policy.command = self.command.copy()
            if not policy.fixture:
                baseline = policy.baseline
                baseline._start(
                    relative,
                    tuple(relative["goal"][r] for r in ("wrist", "left", "right")),
                )
                # An archived tray executor initializes its commanded joints to HOME
                # on first use. Seed its native detect phase at the actual command.
                for leaf in (baseline.executor.bolt, baseline.executor.washer):
                    leaf.episode = obs["episode_id"]
                    leaf.responses = {}
                    leaf.command = self.command.copy()
                    leaf.stage, leaf.stage_step, leaf.target, leaf.retries = (
                        "detect",
                        0,
                        None,
                        0,
                    )

    def _sync_archive(self):
        policy = self.archived.original
        if self.archived.goal is None:
            if getattr(policy, "fixture", False):
                policy.command = self.command.copy()
            leaf = self._archive_leaf()
            if leaf is not None and hasattr(leaf, "command"):
                leaf.command = self.command.copy()

    def _archive_action(self, obs):
        if self.legacy_origin is None:
            self._start_archive(obs)
        packet = dict(obs, step=self.legacy_tick)
        result = self.archived.act(packet)
        diag = self.archived.diagnostics()
        self.last_phase = str(diag.get("stage") or "archive").split("/")[-1]
        self.reason = diag.get("reason")
        return result

    def _learned_action(self, obs):
        self.stopped = None
        self.learned_passes += 1
        result = self._execute(obs) if self.skill is not None else self._choose(obs)
        self.last_phase = (
            str(self.skill.stage) if self.skill is not None else "localize"
        )
        return result

    def _archive_geometry(self):
        if self.archived.goal is not None:
            return None, None
        leaf = self._archive_leaf()
        if leaf is None or self.last_phase not in PICKUP_PHASES:
            return None, None
        xy = getattr(leaf, "target", None)
        if xy is None:
            xy = getattr(leaf, "xy", None)
        if xy is None or np.asarray(xy).shape != (2,):
            return None, None
        return ("archived", type(leaf).__name__, "pickup"), np.r_[xy, TABLE_Z]

    def _learned_geometry(self):
        a = self.active
        if a is None or self.transform is None:
            return None, None, None
        pickup = self.last_phase in PICKUP_PHASES
        point = a.source_xyz if pickup else a.target_xyz
        reason = "low_confidence" if a.confidence < 0.5 else None
        if pickup:
            part = _localize(self.current).get(a.source_class)
            if part is not None and part.confidence >= 0.5:
                if np.linalg.norm(np.asarray(point) - part.xyz) > JUMP_M:
                    reason = "geometry_disagrees"
                point = part.xyz
        rotation, translation = self.transform
        return (
            (a.source_class, a.seat_name, "pickup" if pickup else "place"),
            rotation @ point + translation,
            reason,
        )

    def _begin_recovery(self, obs, reason, key=None, point=None):
        self.pending = {
            "reason": reason,
            "key": key,
            "point": point,
            "prior": self.targets.get(key),
            "assignment": self.active,
        }
        self.recovery_count += 1
        self.stopped = None
        self.last_guard = reason
        self.last_phase = "reobserve"
        return self._view_motion(obs)

    def _fallback(self, obs, reason):
        self.route = "archived"
        self.legacy_origin = None
        self.localizing_since = None
        self.skill, self.active, self.stopped = None, None, None
        self.fallback_count += 1
        self.last_guard = reason
        result = self._archive_action(obs)
        if self._archive_unresolved():
            # The legacy locator can itself abstain on a new assembly. A new
            # camera position is useful even when neither estimator has a pose.
            self.route = "learned"
            self.legacy_origin = None
            self.plan = ()
            self.last_phase = "search"
            return self._view_motion(obs)
        return result

    def _archive_unresolved(self):
        if self.last_phase in {"hold", "missing", "failed"}:
            return True
        if self.last_phase == "await_score" and self.archived.goal is None:
            finished = self.archived.original.finished
            return not finished or not all(item.get("done") for item in finished)
        return False

    def _recover(self, obs):
        old, self.pending = self.pending, None
        if self.route == "archived":
            # Re-run the baseline's metric optical locator on the new camera frame.
            self.legacy_origin = None
            result = self._archive_action(obs)
            key, fresh = self._archive_geometry()
            if fresh is not None and reachable(fresh):
                if old["key"] == key and not (
                    stable(old["point"], fresh) or stable(old["prior"], fresh)
                ):
                    return self._recover_learned(obs, old)
                self.targets[key] = fresh.copy()
            elif old["key"] is not None or self._archive_unresolved():
                return self._recover_learned(obs, old)
            return result
        return self._recover_learned(obs, old)

    def _recover_learned(self, obs, old):
        self.learned_passes += 1
        self._observe(obs, all_views=True)
        estimates = self._infer(obs) if self.transform is not None else []
        previous = old["assignment"]
        for a in estimates:
            if previous is not None and (a.source_class, a.seat_name) != (
                previous.source_class,
                previous.seat_name,
            ):
                continue
            if a.confidence < 0.5:
                continue
            rotation, translation = self.transform
            part = _localize(self.current).get(a.source_class)
            if part is None or part.confidence < 0.5 or len(part.views) < 2:
                continue
            # The two fresh camera rays must agree on a reachable source; a
            # confirmed new location supersedes a stale locked estimate.
            pickup = rotation @ part.xyz + translation
            destination = rotation @ a.target_xyz + translation
            if not reachable(pickup) or not reachable(destination):
                continue
            a = replace(a, source_xyz=tuple(part.xyz))
            self.targets[(a.source_class, a.seat_name, "pickup")] = pickup.copy()
            self.route = "learned"
            self.plan, self.active = (a,), a
            if (
                self.grip < 0.5
                and isinstance(self.skill, GenericSkill)
                and self.skill.held is not None
            ):
                self.skill.assignment = a
                self.skill.seat_bias = None
            else:
                self.skill = GenericSkill(a, obs["step"], self.command)
            self.skill.retry = self.retry
            result = self._execute(obs, already_fresh=True)
            self.last_phase = self.skill.stage if self.skill else "localize"
            if (
                not localization_has_no_motion(result, self.last_phase)
                and self.stopped is None
            ):
                return result
        return self._fallback(obs, "archived_localization_after_reobserve")

    def _proposal(self, obs):
        if self.route is None:
            self.route = (
                "archived" if ordinary_request(obs["instruction"]) else "learned"
            )
        if (
            self.localizing_since is not None
            and obs["step"] - self.localizing_since >= LOCALIZATION_STEPS
        ):
            self.pending = None
            return self._fallback(obs, "localization_budget")
        if self.pending is not None:
            return self._recover(obs)
        if self.route == "archived":
            result = self._archive_action(obs)
            key, point = self._archive_geometry()
            reason = (
                "archived_localization_unresolved"
                if self._archive_unresolved()
                else None
            )
        else:
            result = self._learned_action(obs)
            key, point, reason = self._learned_geometry()
            if (
                self.stopped
                or localization_has_no_motion(result, self.last_phase)
                or "geometry_disagrees" in str(self.reason)
            ):
                reason = self.stopped or self.reason or "low_confidence"
        if point is not None:
            if not reachable(point):
                reason = "target_outside_workspace"
            elif (
                key in self.targets
                and np.linalg.norm(point - self.targets[key]) > JUMP_M
            ):
                reason = "target_jump"
        if reason:
            if self.localizing_since is None:
                self.localizing_since = obs["step"]
            return self._begin_recovery(obs, reason, key, point)
        if point is not None:
            self.targets[key] = point.copy()
        return result

    def act(self, observation):
        obs = {key: observation[key] for key in WIRE if key in observation}
        if self.episode != obs["episode_id"]:
            self._reset(obs["episode_id"])
        step = int(obs["step"])
        if step in self.history:
            return self.history[step]
        self.last_guard = None
        start = monotonic()
        proposal = self._proposal(obs)
        if self.route == "learned" and self.last_phase in {
            "localize",
            "observe",
            "reobserve",
            "detect",
        }:
            if self.localizing_since is None:
                self.localizing_since = step
            remaining = LOCALIZATION_STEPS - (step - self.localizing_since)
            if proposal.get("type") == "action_chunk":
                proposal = dict(
                    proposal, actions=proposal["actions"][: max(1, remaining)]
                )
        elif self.pending is None:
            self.localizing_since = None
        response, final_command, guard_reason = guard_chunk(
            proposal, self.command, obs, self.grip
        )
        self.command = np.asarray(final_command).copy()
        actions = (
            response["actions"] if response["type"] == "action_chunk" else [response]
        )
        self.grip = float(actions[-1]["gripper"])
        if guard_reason:
            self.last_guard = guard_reason
        if self.route == "archived" and self.pending is None:
            self.legacy_tick += len(actions)
            if len(actions) != len(proposal.get("actions", [proposal])):
                # The archive accepted a longer proposal. Keep its next request
                # and timeout clock on the number of steps actually emitted.
                if self.archived.goal is not None:
                    self.archived.expected = self.legacy_tick
                elif self.archived.original.fixture:
                    self.archived.original.expected = self.legacy_tick
                else:
                    self.archived.original.baseline.next_step = self.legacy_tick
            if guard_reason or self.legacy_origin != 0:
                self._sync_archive()
        elif self.skill is not None:
            self.skill.sync_command(self.command)
        self.history[step] = response
        self.act_seconds += monotonic() - start
        diag = self.diagnostics()
        signature = (self.route, self.last_phase, self.last_guard, self.fallback_count)
        if signature != self.last_report and os.environ.get("RC_E_TRACE") == "1":
            print(
                "RC_PHASE " + json.dumps(dict(step=step, **diag)),
                file=sys.stderr,
                flush=True,
            )
        self.last_report = signature
        return response

    def diagnostics(self):
        return {
            "phase": self.last_phase,
            "route": self.route,
            "reason": self.reason,
            "motion_guard": self.last_guard,
            "guard_reobservations": self.recovery_count,
            "localization_fallbacks": self.fallback_count,
            "localization_start": self.localizing_since,
            "learned_calls": self.learned_passes,
            "stop": self.stopped,
        }
