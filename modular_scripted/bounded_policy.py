"""Guarded execution with one fresh view and a simulator-step localization deadline."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from time import monotonic

import numpy as np
from hybrid.planner import plan_instruction
from kinematics import HOME, TABLE_Z, arm, servo
from transfer_dispatch.policy import TransferDispatchPolicy

from .bounded_motion import guard_chunk
from .generic_policy import TrainedGenericPolicy, hold, placement_state
from .generic_skills import GenericSkill, _pose_command, _rotation
from .goal_assignment import _localize

LOCALIZATION_STEPS = 15
LOCALIZATION_SECONDS = 20.0


class LocalizationBudgetExhausted(RuntimeError):
    pass


class EvidenceUnavailable(RuntimeError):
    """Explicit early episode failure after bounded real observation attempts."""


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
        self.incident = None
        self.localization_seconds = 0.0
        self.localization_clock = getattr(self, "localization_clock", monotonic)
        self.localization_started = None
        self.localization_depth = 0
        self.localization_costs = {}
        self.first_pass_accepts = 0
        self.budget_fallbacks = 0
        self.fallback_reason = None
        self.selected_evidence = None
        self.last_consistent = None
        self.last_observation_step = None
        self.retry.step_limit, self.retry.act_limit_s, self.retry.reserve_steps = (
            1200,
            85.0,
            0,
        )
        self.first_pass_keys = set()
        self.step_recovery = None
        self.reachable_assignments = {}
        self.carried_recoveries = 0
        self.target_recoveries = 0
        self.search_waypoints = 0
        self.last_recovery_reason = None
        self.tracking_seconds = 0.0
        self.tracking_step = None
        self.tracking_side_step = None
        self.placement_counts = {"starts": 0, "cycles": 0, "releases": 0}
        self.placement_observations = 0
        self.last_placement_event = None
        self.grasp_contradictions = 0

    def _remaining_localization(self):
        live = (
            0.0
            if self.localization_started is None
            else self.localization_clock() - self.localization_started
        )
        return max(0.0, LOCALIZATION_SECONDS - self.localization_seconds - live)

    def _localization_call(self, kind, function, *args, **kwargs):
        # Keep a measured reserve before each individual inference/registration.
        reserve = max(0.05, self.localization_costs.get(kind, 0.25) * 1.5)
        if self._remaining_localization() <= reserve:
            raise LocalizationBudgetExhausted(kind)
        outer = self.localization_depth == 0
        start = self.localization_clock()
        if outer:
            self.localization_started = start
        self.localization_depth += 1
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = max(0.0, self.localization_clock() - start)
            self.localization_costs[kind] = max(
                elapsed, self.localization_costs.get(kind, 0.0)
            )
            self.localization_depth -= 1
            if outer:
                self.localization_seconds += elapsed
                self.localization_started = None

    def _stamp_current_views(self, obs, *, all_views):
        palm = [*obs["proprio"]["ee_pos"], *obs["proprio"]["ee_quat"]]
        for role in ("wrist", "left", "right") if all_views else ("wrist",):
            if role in self.current:
                self.current[role] = dict(
                    self.current[role],
                    observation_step=int(obs["step"]),
                    observation_palm=palm.copy(),
                )
                if role == "wrist" and role in self.current_bgr:
                    self.current[role]["bgr"] = self.current_bgr[role]

    def _observe(self, obs, *, all_views):
        if isinstance(self.skill, GenericSkill) and self.skill.force_fresh_views:
            # A single synchronized triplet per recovery cycle. This is the
            # same vision stack used for servoing, at a different wrist pose.
            step = int(obs["step"])
            if self.tracking_side_step != step and self.act_seconds < 83.0:
                started = self.localization_clock()
                super()._observe(obs, all_views=True)
                self._stamp_current_views(obs, all_views=True)
                self.tracking_seconds += self.localization_clock() - started
                self.tracking_step = self.tracking_side_step = (
                    self.last_observation_step
                ) = step
                self.placement_observations += 1
            return
        # Once a real target is committed, cadence-limited visual servoing is
        # execution feedback, not another semantic localization attempt. Its
        # measured time still spends the common /act budget.
        committed = (
            self.active is not None
            and self._assignment_identity(self.active) in self.reachable_assignments
            and self.skill is not None
        )
        tracking_stage = committed and (
            str(self.skill.stage)
            in {
                "approach",
                "descend",
                "close",
                "lift",
                "carry",
                "align",
                "insert",
                "release",
                "retreat",
                "verify",
                "recover",
            }
            or getattr(self.skill, "final_placement_active", False)
            or (self.step_recovery is not None and self.step_recovery["carried"])
        )
        if tracking_stage and self._remaining_localization() <= max(
            0.05,
            *(
                self.localization_costs.get(kind, 0.25) * 1.5
                for kind in ("predict", "observe")
            ),
        ):
            step = int(obs["step"])
            if (
                self.tracking_step is None or step - self.tracking_step >= 8
            ) and self.act_seconds < 83.0:
                sides = (
                    self.tracking_side_step is None
                    or step - self.tracking_side_step >= 24
                )
                start = self.localization_clock()
                super()._observe(obs, all_views=sides)
                self._stamp_current_views(obs, all_views=sides)
                self.tracking_seconds += max(0.0, self.localization_clock() - start)
                self.tracking_step = self.last_observation_step = step
                if sides:
                    self.tracking_side_step = step
            return None
        predict = self.perception.predict
        # Preserve a coherent previous observation if the next view cannot fit.
        fields = (
            "goals",
            "goal_bgr",
            "goal_parts",
            "current",
            "current_bgr",
            "side_registrations",
            "transform",
            "transform_quality",
        )
        prior = {name: getattr(self, name) for name in fields}
        prior["current"] = self.current.copy()
        prior["current_bgr"] = self.current_bgr.copy()
        self.perception.predict = lambda *a, **kw: self._localization_call(
            "predict", predict, *a, **kw
        )
        try:
            result = self._localization_call(
                "observe", super()._observe, obs, all_views=all_views
            )
            self._stamp_current_views(obs, all_views=all_views)
            self.last_observation_step = obs["step"]
            return result
        except LocalizationBudgetExhausted:
            for name, value in prior.items():
                setattr(self, name, value)
            raise
        finally:
            self.perception.predict = predict

    def _infer(self, obs, **kwargs):
        return self._localization_call("infer", super()._infer, obs, **kwargs)

    def _new_incident(self, obs):
        if self.incident is None:
            self.incident = {
                "start": obs["step"],
                "reobserved": False,
                "fallback": False,
                "archive_attempted": False,
                "committed": False,
                "blocked": False,
                "assignment": self.active,
                "skill": self.skill,
                "goal": None,
                "origin": None,
            }
            self.localizing_since = obs["step"]
        return self.incident

    def _commit_recovery(self, obs, evidence, goal=None):
        incident = self._new_incident(obs)
        incident["committed"] = True
        incident["goal"] = None if goal is None else np.asarray(goal).copy()
        measured = np.asarray(obs.get("proprio", {}).get("ee_pos", ()), dtype=float)
        incident["origin_joints"] = np.asarray(
            obs.get("proprio", {}).get("joint_pos", ()), dtype=float
        ).copy()
        incident["origin"] = (
            measured.copy()
            if measured.shape == (3,) and np.isfinite(measured).all()
            else None
        )
        self.selected_evidence = evidence
        self.stopped = None

    def _measured_progress(self, obs):
        incident = self.incident
        if incident is None or not incident["committed"] or incident["origin"] is None:
            return False
        current = np.asarray(obs.get("proprio", {}).get("ee_pos", ()), dtype=float)
        if current.shape != (3,) or not np.isfinite(current).all():
            return False
        origin, goal = incident["origin"], incident["goal"]
        delta = current - origin
        commanded = arm(self.command)[0] - origin
        # A lateral clearance or upward transport waypoint is real progress,
        # even when its straight-line distance to the final seat increases.
        toward_command = (
            np.linalg.norm(commanded) > 1e-8
            and np.dot(delta, commanded) / np.linalg.norm(commanded) >= 0.004
        )
        toward_goal = (
            goal is not None
            and np.linalg.norm(origin - goal) - np.linalg.norm(current - goal) >= 0.004
        )
        joints = np.asarray(obs.get("proprio", {}).get("joint_pos", ()), dtype=float)
        old_joints = incident.get("origin_joints", np.empty(0))
        joint_progress = False
        if joints.shape == old_joints.shape == (6,) and np.isfinite(joints).all():
            motion = joints - old_joints
            demand = self.command - old_joints
            joint_progress = (
                np.linalg.norm(motion) >= 0.025 and np.dot(motion, demand) > 0
            )
        if toward_goal or toward_command or joint_progress:
            self.incident = None
            self.localizing_since = None
            return True
        return False

    def _unavailable(self, obs, reason):
        return self._queue_step_recovery(obs, reason)

    @staticmethod
    def _assignment_identity(assignment):
        return (
            assignment.source_class,
            assignment.seat_name,
            assignment.target_pose,
            assignment.support_class,
        )

    def _remember_assignment(self, assignment):
        if (
            assignment is not None
            and self._assignment_goal(assignment, False) is not None
        ):
            self.reachable_assignments[self._assignment_identity(assignment)] = (
                assignment
            )

    def _best_recovery_assignment(self, assignment):
        if assignment is not None:
            key = self._assignment_identity(assignment)
            if self._assignment_goal(assignment, False) is not None:
                self._remember_assignment(assignment)
                return assignment
            previous = self.reachable_assignments.get(key)
            if (
                previous is not None
                and self._assignment_goal(previous, False) is not None
            ):
                return previous
        if self.last_consistent is not None:
            previous = self.last_consistent[1]
            if (
                assignment is None
                or self._assignment_identity(previous)
                == self._assignment_identity(assignment)
            ) and self._assignment_goal(previous, False) is not None:
                return previous
        return None

    def _recovery_motion(self, obs, target, grip):
        # Full palm orientation is preserved while backing off or revisiting a
        # view. No source or seat position is invented by this motion generator.
        count = min(8, max(1, 1200 - int(obs["step"])))
        rotation = _rotation(obs["proprio"])
        final = _pose_command(self.command, target, rotation, count, 0.01)
        delta = (final - self.command) / count
        action = {
            "type": "joint_delta",
            "values": delta.tolist(),
            "gripper": float(grip),
        }
        return {
            "type": "action_chunk",
            "actions": [action.copy() for _ in range(count)],
        }

    def _queue_step_recovery(
        self, obs, reason, *, skill=None, assignment=None, resume_stage=None
    ):
        if self.step_recovery is None:
            skill = self.skill if skill is None else skill
            assignment = self.active if assignment is None else assignment
            carried = self.grip < 0.8 or (
                skill is not None
                and getattr(skill, "held", None) is not None
                and float(getattr(skill, "grip", self.grip)) < 0.8
            )
            ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
            if ee.shape != (3,) or not np.isfinite(ee).all():
                raise ValueError("Recovery requires finite measured palm position")
            backoff = ee + [0.0, 0.0, 0.03]
            if not reachable(backoff):
                home = arm(HOME)[0]
                direction = home - ee
                backoff = ee + direction * min(
                    1.0, 0.03 / max(1e-8, np.linalg.norm(direction))
                )
            self.step_recovery = {
                "mode": "backoff",
                "start": obs["step"],
                "origin": ee.copy(),
                "goal": backoff,
                "skill": skill,
                "assignment": self._best_recovery_assignment(assignment),
                "requested": assignment,
                "grip": float(self.grip),
                "carried": carried,
                "resume_stage": resume_stage or getattr(skill, "stage", None),
                "observe_step": obs["step"],
                "search_index": 0,
            }
            self.carried_recoveries += int(carried)
            self.target_recoveries += 1
        self.last_recovery_reason = reason
        self.fallback_reason = reason
        self.pending = None
        self.incident = None
        self.localizing_since = None
        self.stopped = None
        self.route = "recovery"
        self.last_phase = self.step_recovery["mode"]
        return self._step_recovery_proposal(obs)

    def _resume_recovery_skill(self, obs, state, assignment):
        skill = state["skill"]
        if state["carried"]:
            if skill is None:
                return False
            hook = getattr(skill, "recover_target", None)
            if hook is not None:
                if not hook(assignment, obs["step"]):
                    return False
            else:
                # Resume an archived held primitive in-place. Never reset it or
                # replace it with an empty-hand GenericSkill.
                leaf = getattr(skill, "leaf", None) or skill
                primitive = getattr(leaf, "primitive", None)
                if primitive is None:
                    return False
                rotation, translation = self.transform
                target = rotation @ np.asarray(assignment.target_xyz) + translation
                for name in ("pocket", "hole", "place_xy"):
                    if hasattr(primitive, name):
                        setattr(primitive, name, target[:2].copy())
                leaf.assignment = assignment
                leaf.failed = primitive.failed = False
                leaf.done = primitive.done = False
                primitive.stage = (
                    state["resume_stage"]
                    if state["resume_stage"] not in {"failed", "recover", None}
                    else "align"
                )
                for timer in ("start", "stage_step"):
                    if hasattr(primitive, timer):
                        setattr(primitive, timer, obs["step"])
                leaf.responses.clear()
                if hasattr(skill, "failed"):
                    skill.failed = False
            skill.grip = state["grip"]
        else:
            current = _localize(self.current).get(assignment.source_class)
            fresh = (
                current is not None
                and current.confidence >= 0.35
                and len(current.views) >= 2
                and self.last_observation_step is not None
                and obs["step"] - self.last_observation_step <= 15
            )
            if not fresh:
                # Revisit a same-identity previously reachable source at a high
                # standoff. Contact still requires a new source observation.
                source = self._assignment_goal(assignment, True)
                if source is None:
                    return False
                goal = source + [0.0, 0.0, 0.25]
                goal[2] = max(goal[2], TABLE_Z + 0.115 + 0.133 + 0.022)
                ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
                if reachable(goal) and np.linalg.norm(ee - goal) > 0.012:
                    state["goal"] = goal
                    state["mode"] = "guarded_approach"
                    state["observe_step"] = obs["step"] + 64
                    self.last_phase = "guarded_previous_approach"
                    self.selected_evidence = "previous_reachable_source_standoff"
                return False
            assignment = replace(assignment, source_xyz=tuple(current.xyz))
            skill = GenericSkill(assignment, obs["step"], self.command.copy())
        skill.step_limit, skill.act_limit_s = 1200, 85.0
        skill.retry = self.retry
        skill.sync_command(self.command)
        self.skill, self.active = skill, assignment
        self.plan = tuple(
            assignment if a.source_class == assignment.source_class else a
            for a in self.plan
        ) or (assignment,)
        self._remember_assignment(assignment)
        self.step_recovery = None
        self.route = "learned"
        self.reason = (
            "resumed_carried_alignment"
            if state["carried"]
            else "resumed_reachable_assignment"
        )
        self.selected_evidence = "reachable_previous_or_refreshed_assignment"
        return True

    def _step_recovery_proposal(self, obs):
        state = self.step_recovery
        if int(obs["step"]) >= 1200:
            return hold(state["grip"], 1)
        ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
        if state["mode"] == "backoff":
            self.last_phase = "backoff"
            if (
                np.linalg.norm(ee - state["goal"]) > 0.008
                and obs["step"] - state["start"] < 40
            ):
                return self._recovery_motion(obs, state["goal"], state["grip"])
            state["mode"] = "observe"
        if state["mode"] == "guarded_approach":
            self.last_phase = "guarded_previous_approach"
            if (
                np.linalg.norm(ee - state["goal"]) > 0.012
                and obs["step"] < state["observe_step"]
            ):
                return self._recovery_motion(obs, state["goal"], state["grip"])
            state["mode"] = "observe"
        if state["mode"] == "search":
            self.last_phase = "active_observation"
            # A purposeful view gets enough physical time; do not spend repeated
            # inference calls while the same camera waypoint is still settling.
            if obs["step"] < state["observe_step"]:
                return self._recovery_motion(obs, state["goal"], state["grip"])
            state["mode"] = "observe"
        self.last_phase = "reestimate_target"
        try:
            self._observe(obs, all_views=True)
            estimates = self._infer(obs) if self.transform is not None else ()
            requested = state["requested"]
            compatible = [
                a
                for a in estimates
                if (
                    requested is None
                    or self._assignment_identity(a)
                    == self._assignment_identity(requested)
                )
                and self._assignment_goal(a, False) is not None
            ]
            if compatible:
                state["assignment"] = max(compatible, key=lambda a: a.confidence)
                self._remember_assignment(state["assignment"])
        except LocalizationBudgetExhausted:
            self.budget_fallbacks += 1
        assignment = state["assignment"] or self._best_recovery_assignment(
            state["requested"]
        )
        if assignment is not None and self._resume_recovery_skill(
            obs, state, assignment
        ):
            return self._execute(obs, already_fresh=True)
        if state["mode"] == "guarded_approach":
            return self._recovery_motion(obs, state["goal"], state["grip"])
        # No target estimate: keep the grasp and visit bounded, known reachable
        # camera poses; newly observed targets may resume the same assignment.
        offsets = (
            (0.03, 0.0, 0.03),
            (0.0, 0.03, 0.03),
            (-0.03, 0.0, 0.03),
            (0.0, -0.03, 0.03),
        )
        for _ in offsets:
            offset = offsets[state["search_index"] % len(offsets)]
            state["search_index"] += 1
            candidate = state["origin"] + offset
            if reachable(candidate):
                state["goal"] = candidate
                break
        state["mode"] = "search"
        state["observe_step"] = obs["step"] + 32
        self.search_waypoints += 1
        self.last_phase = "active_observation"
        return self._recovery_motion(obs, state["goal"], state["grip"])

    def _execute(self, obs, *, already_fresh=False):
        saved, assignment = self.skill, self.active
        if saved is None:
            return self._queue_step_recovery(obs, "missing_active_skill")
        saved.step_limit, saved.act_limit_s = 1200, 85.0
        stage = str(saved.stage)
        if assignment is not None and self._assignment_goal(assignment, False) is None:
            return self._queue_step_recovery(
                obs,
                "unreachable_target",
                skill=saved,
                assignment=assignment,
                resume_stage=stage,
            )
        self._remember_assignment(assignment)
        # The grasp waypoint is fixed during descent. Each action still reads
        # measured joints and palm pose. A guard-shortened chunk can be one
        # step long; refresh its visual target at a physical-step cadence.
        if (
            isinstance(saved, GenericSkill)
            and stage == "descend"
            and self.step_recovery is None
            and self.last_observation_step is not None
            and 0 <= obs["step"] - self.last_observation_step < 12
        ):
            already_fresh = True
        before = (
            saved.placement_telemetry() if isinstance(saved, GenericSkill) else None
        )
        previous_misses = getattr(saved, "grasp_contradictions", 0)
        if isinstance(saved, GenericSkill) and saved.force_fresh_views:
            self._observe(obs, all_views=True)
            already_fresh = True
        try:
            result = super()._execute(obs, already_fresh=already_fresh)
        except LocalizationBudgetExhausted:
            self.budget_fallbacks += 1
            if (
                self.grip < 0.8
                and assignment is not None
                and self._assignment_identity(assignment) in self.reachable_assignments
            ):
                # Retain the previously verified goal once expensive perception
                # is exhausted; the held part and finite motion remain guarded.
                result = super()._execute(obs, already_fresh=True)
            else:
                return self._queue_step_recovery(
                    obs,
                    "perception_budget_revisit",
                    skill=saved,
                    assignment=assignment,
                    resume_stage=stage,
                )
        if isinstance(saved, GenericSkill):
            self.grasp_contradictions += saved.grasp_contradictions - previous_misses
            after = saved.placement_telemetry() or {}
            for key in self.placement_counts:
                self.placement_counts[key] += after.get(key, 0) - (before or {}).get(
                    key, 0
                )
            if after.get("starts"):
                self.last_placement_event = after
            if after.get("releases") and saved.failed and saved.grip >= 0.8:
                # A failed verification is a new planning decision. The old
                # held-object transform is invalid after opening the fingers.
                return result
        if getattr(saved, "failed", False) or str(saved.stage) == "recover":
            # super() can clear the only reference; restore the original object
            # before dispatching the backoff/re-estimation state machine.
            self.skill, self.active = saved, assignment
            return self._queue_step_recovery(
                obs,
                "skill_recovery:" + str(saved.reason),
                skill=saved,
                assignment=assignment,
                resume_stage=stage,
            )
        return result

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
        if not reachable(goal):
            return hold(self.grip, 1)
        for _ in range(6):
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
        if self.last_phase in PICKUP_PHASES | {
            "start",
            "reobserve",
            "search",
            "hold",
            "missing",
            "failed",
        }:
            result = self._localization_call("archive", self.archived.act, packet)
        else:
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
        incident = self._new_incident(obs)
        if incident["reobserved"]:
            return self._fallback(obs, reason)
        incident["reobserved"] = True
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
        # A carried object keeps its original command, grasp and stage. Do not
        # manufacture an empty-hand camera trajectory or reset its pickup.
        return hold(self.grip, 1) if self.grip < 0.8 else self._view_motion(obs)

    def _fallback(self, obs, reason):
        incident = self._new_incident(obs)
        self.pending = None
        self.fallback_reason = reason
        self.last_guard = reason
        if incident["fallback"]:
            return self._unavailable(obs, reason)
        incident["fallback"] = True
        self.fallback_count += 1
        if self.grip < 0.8:
            # Keep the same primitive/assignment while carrying, even if a source
            # detector is now occluded by the grasp.
            if self.skill is not None:
                self.route = "learned"
                self._commit_recovery(
                    obs,
                    "carried_existing_skill",
                    self._assignment_goal(self.active, False),
                )
                return self._execute_recovery(obs)
            if self.route == "archived" and self.legacy_origin is not None:
                self._commit_recovery(obs, "carried_existing_archive")
                return self._archive_action(obs)
            return self._unavailable(obs, "carrying_without_resumable_skill")
        grounded = self._grounded_recovery(obs)
        if grounded is not None:
            return grounded
        # Dispatch at most once. A true archive abstention is terminal for this
        # incident, never an invitation to reset the learned observer deadline.
        if (
            not incident["archive_attempted"]
            and self._remaining_localization()
            > self.localization_costs.get("archive", 0.25) * 1.5
        ):
            self.route = "archived"
            self.legacy_origin = None
            incident["archive_attempted"] = True
            try:
                result = self._archive_action(obs)
                if not self._archive_unresolved():
                    _, point = self._archive_geometry()
                    self._commit_recovery(obs, "fresh_archived_optical", point)
                    return result
            except LocalizationBudgetExhausted:
                pass
        if not incident["reobserved"]:
            # One finite viewpoint, never a cyclic scanner, when no usable
            # assignment exists. The next call either grounds it or fails early.
            return self._begin_recovery(obs, "no_verified_reachable_target")
        return self._unavailable(obs, "no_verified_reachable_target")

    def _execute_recovery(self, obs):
        result = self._execute(obs, already_fresh=True)
        self.last_phase = (
            str(self.skill.stage) if self.skill is not None else "localize"
        )
        return result

    def _assignment_goal(self, assignment, pickup):
        if assignment is None or self.transform is None:
            return None
        rotation, translation = self.transform
        point = (
            rotation
            @ np.asarray(assignment.source_xyz if pickup else assignment.target_xyz)
            + translation
        )
        return point if reachable(point) else None

    def _grounded_recovery(self, obs):
        from .locked_primitives import fixture_sequence, locked_skill, tray_sequence

        if self.transform is None:
            return None
        current = _localize(self.current)
        completed = tuple(
            a
            for a in self.plan
            if placement_state(a, current, self.goal_parts or {}) == "satisfied"
        )
        # These factories perform their own real optical source/seat fits.
        for factory_name, factory in (
            ("fixture_sequence", fixture_sequence),
            ("tray_sequence", tray_sequence),
        ):
            try:
                kwargs = {"completed": completed}
                if factory is fixture_sequence:
                    kwargs["allow_single"] = True
                sequence = self._localization_call(
                    "ground_" + factory_name,
                    factory,
                    obs,
                    self.command,
                    self.transform,
                    current,
                    **kwargs,
                )
            except LocalizationBudgetExhausted:
                sequence = None
            if sequence is None:
                continue
            if any(
                self._assignment_goal(a, True) is None
                or self._assignment_goal(a, False) is None
                for a in sequence.assignments
            ):
                continue
            self.plan = completed + tuple(sequence.assignments)
            self.active, self.skill = sequence.assignment, sequence
            self.skill.retry = self.retry
            self.route = "learned"
            self._commit_recovery(
                obs,
                "fresh_archived_grounded_sequence",
                self._assignment_goal(self.active, True),
            )
            return self._execute_recovery(obs)
        # After a budget deadline accept the best consistent multi-view estimate,
        # including lower confidence, rather than restarting semantic resolution.
        if (
            self.last_observation_step is None
            or not 0 <= obs["step"] - self.last_observation_step <= LOCALIZATION_STEPS
        ):
            return None
        candidates = list(self.plan)
        if self.active is not None:
            candidates.insert(0, self.active)
        if (
            self.last_consistent is not None
            and 0 <= obs["step"] - self.last_consistent[0] <= LOCALIZATION_STEPS
        ):
            candidates.append(self.last_consistent[1])
        for assignment in candidates:
            if assignment in completed:
                continue
            source = current.get(assignment.source_class)
            if source is None or source.confidence < 0.35 or len(source.views) < 2:
                continue
            if (
                not np.isfinite(source.xyz).all()
                or np.linalg.norm(np.asarray(assignment.source_xyz) - source.xyz)
                > CONSISTENT_M
            ):
                continue
            a = replace(assignment, source_xyz=tuple(source.xyz))
            if (
                self._assignment_goal(a, True) is None
                or self._assignment_goal(a, False) is None
            ):
                continue
            try:
                skill = self._localization_call(
                    "locked_skill",
                    locked_skill,
                    a,
                    self.command,
                    obs,
                    self.transform,
                    any(done.seat_name == "hex_m30" for done in completed),
                )
            except LocalizationBudgetExhausted:
                skill = None
            if skill is not None and getattr(skill, "operation", None) in {
                "bore",
                "pocket",
            }:
                # Evaluate the archived first-observation binding without sending
                # its proposed action. LockedSkill caches this step idempotently.
                skill.retry = self.retry
                try:
                    self._localization_call(
                        "locked_bind",
                        skill.act,
                        obs,
                        self.current,
                        self.transform,
                        self.act_seconds,
                    )
                    if skill.failed:
                        skill = None
                except LocalizationBudgetExhausted:
                    skill = None
            if skill is None:
                skill = GenericSkill(a, obs["step"], self.command.copy())
            self.active, self.skill = a, skill
            self.skill.retry = self.retry
            self.plan = tuple(
                a if old.source_class == a.source_class else old for old in self.plan
            ) or (a,)
            self.route = "learned"
            self._commit_recovery(
                obs, "consistent_multiview_assignment", self._assignment_goal(a, True)
            )
            return self._execute_recovery(obs)
        return None

    def _archive_unresolved(self):
        if self.last_phase in {"hold", "missing", "failed"}:
            return True
        if self.last_phase == "await_score" and self.archived.goal is None:
            finished = self.archived.original.finished
            return not finished or not all(item.get("done") for item in finished)
        return False

    def _recover(self, obs):
        old, self.pending = self.pending, None
        if self.grip < 0.8:
            return self._fallback(obs, "carried_reobserve_resume")
        if self.route == "archived":
            self.legacy_origin = None
            self.incident["archive_attempted"] = True
            result = self._archive_action(obs)
            key, fresh = self._archive_geometry()
            if (
                fresh is not None
                and reachable(fresh)
                and (
                    old["key"] != key
                    or stable(old["point"], fresh)
                    or stable(old["prior"], fresh)
                )
                and not self._archive_unresolved()
            ):
                self.targets[key] = fresh.copy()
                self._commit_recovery(obs, "fresh_archived_optical", fresh)
                return result
        return self._recover_learned(obs, old)

    def _recover_learned(self, obs, old):
        self.learned_passes += 1
        try:
            self._observe(obs, all_views=True)
            estimates = self._infer(obs) if self.transform is not None else []
            if estimates:
                previous = old["assignment"]
                if previous is not None:
                    estimates = [
                        a
                        for a in estimates
                        if (a.source_class, a.seat_name, a.target_pose)
                        == (
                            previous.source_class,
                            previous.seat_name,
                            previous.target_pose,
                        )
                    ]
                # Retain the original plan and completed assignments.
                known = {a.source_class for a in estimates}
                self.plan = tuple(
                    a for a in self.plan if a.source_class not in known
                ) + tuple(estimates)
        except LocalizationBudgetExhausted:
            self.budget_fallbacks += 1
        return self._fallback(obs, "grounded_after_one_reobserve")

    def _proposal(self, obs):
        if self.step_recovery is not None:
            return self._step_recovery_proposal(obs)
        self._measured_progress(obs)
        if self.incident is not None and self.incident["blocked"]:
            return self._queue_step_recovery(obs, self.stopped or "target_unavailable")
        try:
            return self._propose(obs)
        except LocalizationBudgetExhausted as exc:
            self.budget_fallbacks += 1
            return self._fallback(obs, "wall_budget:" + str(exc))

    def _propose(self, obs):
        if self.route is None:
            self.route = (
                "archived" if ordinary_request(obs["instruction"]) else "learned"
            )
        if (
            self.localizing_since is not None
            and obs["step"] - self.localizing_since >= LOCALIZATION_STEPS
        ):
            self.pending = None
            if self.incident is not None and self.incident["committed"]:
                return self._unavailable(obs, "no_measured_progress_after_commit")
            self.budget_fallbacks += 1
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
            if self.step_recovery is not None:
                self.last_phase = self.step_recovery["mode"]
                return result
            if (
                isinstance(self.skill, GenericSkill)
                and self.skill.final_placement_active
            ):
                # The scripted cycle has an assigned, workspace-checked seat.
                # It owns its two attempts and release. The joint/force-proxy
                # guards below remain on every emitted command.
                self.incident = self.pending = self.localizing_since = None
                return result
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
        if (
            reason == "low_confidence"
            and self.incident is not None
            and self.incident["committed"]
            and point is not None
            and reachable(point)
        ):
            reason = None
        if reason:
            if self.localizing_since is None:
                self.localizing_since = obs["step"]
            return self._begin_recovery(obs, reason, key, point)
        if point is not None:
            self.targets[key] = point.copy()
            if self.active is not None:
                self.last_consistent = (obs["step"], self.active)
                self._remember_assignment(self.active)
        if self.incident is None:
            if key is not None and key not in self.first_pass_keys:
                self.first_pass_accepts += 1
                self.first_pass_keys.add(key)
            self.selected_evidence = "first_pass_sane"
        elif not self.incident["committed"]:
            self._commit_recovery(obs, "fresh_consistent_estimate", point)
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
        if self.incident is not None:
            if self.localizing_since is None:
                self.localizing_since = step
            remaining = LOCALIZATION_STEPS - (step - self.localizing_since)
            if proposal.get("type") == "action_chunk":
                proposal = dict(
                    proposal, actions=proposal["actions"][: max(1, remaining)]
                )
        elif self.pending is None and self.incident is None:
            self.localizing_since = None
        response, final_command, guard_reason = guard_chunk(
            proposal,
            self.command,
            obs,
            self.grip,
            grasp_descent=(
                self.route == "learned"
                and isinstance(self.skill, GenericSkill)
                and (
                    self.last_phase == "descend"
                    or self.skill.stage
                    in {"descend", "final_align", "final_search", "final_best"}
                )
            ),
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
        signature = (
            self.route,
            self.last_phase,
            self.last_guard,
            self.fallback_count,
            *self.placement_counts.values(),
        )
        tracing = os.environ.get("RC_E_TRACE") == "1"
        descent_sample = self.last_phase == "descend" and isinstance(
            self.skill, GenericSkill
        )
        if tracing and descent_sample:
            signature += (step // 32,)
            diag["descent"] = self.skill.descent_telemetry()
        if tracing and signature != self.last_report:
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
            "localization_seconds": round(self.localization_seconds, 6),
            "localization_remaining_seconds": round(self._remaining_localization(), 6),
            "reobserve_count": self.recovery_count,
            "first_pass_accepts": self.first_pass_accepts,
            "budget_fallbacks": self.budget_fallbacks,
            "fallback_reason": self.fallback_reason,
            "selected_evidence": self.selected_evidence,
            "carried_recoveries": self.carried_recoveries,
            "target_recoveries": self.target_recoveries,
            "search_waypoints": self.search_waypoints,
            "step_recovery_mode": self.step_recovery["mode"]
            if self.step_recovery
            else None,
            "last_recovery_reason": self.last_recovery_reason,
            "tracking_seconds": round(self.tracking_seconds, 6),
            "tracking_step": self.tracking_step,
            "placement_counts": self.placement_counts.copy(),
            "placement_observations": self.placement_observations,
            "last_placement_event": self.last_placement_event,
            "grasp_contradictions": self.grasp_contradictions,
        }
