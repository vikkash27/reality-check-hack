"""Guarded execution with one fresh view and a simulator-step localization deadline."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import replace
from time import monotonic

import numpy as np
from hybrid.planner import plan_instruction
from kinematics import HOME, TABLE_Z, arm, servo
from transfer_dispatch.policy import TransferDispatchPolicy

from .bounded_motion import guard_chunk, jaws_above_block, limit_archived_contact, limit_carry_speed
from .generic_policy import ACT_LIMIT_S, TRANSPORT_ALLOWANCE_S, TrainedGenericPolicy, hold, placement_state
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


# Preserve all qualifiers in the generic resolver. Only an entire ordinary tray
# imperative may reuse the proven tray controller under a synonymous wording.
_SINGLE_TRAY = re.compile(
    r"(?:please )?(?:put|place|drop|move|set|carry|transfer) (?:the |a )?"
    r"(bolt|screw|washer|ring) (?:in|into|to|inside)(?: of)? (?:the |a )?"
    r"(?:tray|bin|box|container|dish)[.!?]?"
)


def execution_instruction(instruction):
    words = " ".join(instruction.casefold().split())
    match = _SINGLE_TRAY.fullmatch(words)
    if match is None or ordinary_request(instruction):
        return instruction
    subject = {"screw": "bolt", "ring": "washer"}.get(match[1], match[1])
    return f"place the {subject} in the tray"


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
            ACT_LIMIT_S,
            0,
        )
        self.first_pass_keys = set()
        self.step_recovery = None
        self.reachable_assignments = {}
        self.carried_recoveries = 0
        self.target_recoveries = 0
        self.search_waypoints = 0
        self.last_recovery_reason = None
        self.archived_recovery_assignment = None
        self.archived_recovery_prior = None
        self.nut_refinement = None
        self.tracking_seconds = 0.0
        self.tracking_step = None
        self.tracking_side_step = None
        self.placement_counts = {"starts": 0, "cycles": 0, "releases": 0}
        self.placement_observations = 0
        self.last_placement_event = None
        self.grasp_contradictions = 0
        self.archive_allowances = {}
        self.archive_served_parts = set()
        self.archive_manual_step = False
        self.part_release_horizons = {}
        self.opened_parts = set()
        self.part_transitions = []
        self.family_complete_abstained = False
        self.family_clauses = None
        self.family_attempted = set()
        self.family_confirmed = {}
        self.family_active_clause = None
        self.family_evidence = []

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
        if hasattr(self.perception, "set_context"):
            self.perception.set_context(self.episode, obs["step"], self.last_phase, obs.get("instruction", ""))
        if (
            isinstance(self.skill, GenericSkill)
            and self.skill.stage == "descend"
            and self.skill.name.startswith(("nut_", "washer_"))
            and self.skill.pose is not None
            and self.skill.pose.mode == "flat"
        ):
            # The descending hand can hide the wrist mask. Refresh both side
            # views before the supported pickup fit's 40-step expiry.
            side_step = min(
                self.current.get(role, {}).get("observation_step", -24)
                for role in ("left", "right")
            )
            all_views = all_views or int(obs["step"]) - side_step >= 24
        if isinstance(self.skill, GenericSkill) and self.skill.force_fresh_views:
            # A single synchronized triplet per recovery cycle. This is the
            # same vision stack used for servoing, at a different wrist pose.
            step = int(obs["step"])
            if self.tracking_side_step != step and self.act_seconds < ACT_LIMIT_S - 2:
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
            or (self.part_transitions and self.skill.stage == "localize")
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
            ) and self.act_seconds < ACT_LIMIT_S - 2:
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
        # Once a partial fallback starts, only the clause controller may expand
        # it. A new complete-plan inference must never replay a confirmed part.
        if self.family_clauses is not None:
            return []
        plan = self._localization_call("infer", super()._infer, obs, **kwargs)
        if not kwargs:
            self.family_complete_abstained = not bool(plan)
        return plan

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
        if self.family_clauses is not None:
            if self.family_active_clause is None:
                return None
            if assignment is not None and any(
                self._assignment_identity(assignment) == self._assignment_identity(done)
                for done in self.family_confirmed.values()
            ):
                return None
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
            if assignment is None:
                assignment = (
                    self.archived_recovery_assignment or self._archived_laydown_assignment()
                )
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
        if self.family_clauses is not None and (
            self.family_active_clause is None or any(
                self._assignment_identity(assignment) == self._assignment_identity(done)
                for done in self.family_confirmed.values()
            )
        ):
            return False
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
        skill.step_limit, skill.act_limit_s = 1200, ACT_LIMIT_S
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
        if state["mode"] == "release":
            # Confirm the commanded opening before another part can approach.
            age = obs["step"] - state["release_start"]
            if age < 12 or (age < 32 and obs["proprio"]["gripper"] < 0.8):
                self.last_phase = "recovery_release"
                return hold(1.0, 4)
            if self._handoff_released_recovery(obs, state):
                return self._execute(obs)
            state.update(
                mode="backoff",
                start=int(obs["step"]),
                origin=ee.copy(),
                goal=ee + [0.0, 0.0, 0.025],
                carried=False,
                grip=1.0,
                skill=None,
                assignment=None,
                search_index=0,
                backoff_complete=False,
                reobserve_attempts=0,
                last_reobserve_step=None,
            )
            if not reachable(state["goal"]):
                state["goal"] = ee.copy()
            self.skill = self.active = None
        if obs["step"] - state["start"] >= 160:
            state.update(mode="release", release_start=int(obs["step"]))
            self.last_phase = "recovery_release"
            return hold(1.0, 4)
        if state["mode"] == "backoff":
            self.last_phase = "backoff"
            if (
                np.linalg.norm(ee - state["goal"]) > 0.008
                and obs["step"] - state["start"] < 40
            ):
                return self._recovery_motion(obs, state["goal"], state["grip"])
            state["backoff_complete"] = np.linalg.norm(ee - state["goal"]) <= 0.008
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
            step = int(obs["step"])
            if (
                state.get("backoff_complete", False)
                and state.get("last_reobserve_step") != step
                and all(
                    self.current.get(role, {}).get("observation_step") == step
                    for role in ("wrist", "left", "right")
                )
            ):
                state["reobserve_attempts"] = state.get("reobserve_attempts", 0) + 1
                state["last_reobserve_step"] = step
            estimates = self._infer(obs) if self.transform is not None else ()
            if (
                not state["carried"]
                and state["requested"] is None
                and self.transform is not None
            ):
                # The optical factories can abstain at the first viewpoint.
                # Retry them on this newly observed triplet after the lift.
                self.step_recovery = None
                grounded = self._grounded_recovery(obs)
                if grounded is not None:
                    return grounded
                self.step_recovery = state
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
                state["assignment"] = min(
                    compatible, key=lambda a: (a.order, -a.confidence)
                )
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
        if state.get("reobserve_attempts", 0) >= 2:
            # The best usable estimate is the measured reachable pose reached
            # after backoff and one real observation/retry cycle. Do not descend
            # again without new target evidence or consume the remaining part's time.
            state.update(mode="release", release_start=int(obs["step"]))
            self.last_phase = "recovery_release"
            return hold(1.0, 4)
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
            # A previous source standoff may already have lifted the hand far
            # above this incident's origin. A lateral camera move must not take
            # the open fingers back down through the clutter they just cleared.
            candidate[2] = max(candidate[2], ee[2])
            if reachable(candidate):
                state["goal"] = candidate
                break
        state["mode"] = "search"
        state["observe_step"] = obs["step"] + 32
        self.search_waypoints += 1
        self.last_phase = "active_observation"
        return self._recovery_motion(obs, state["goal"], state["grip"])

    def _set_part_horizon(self, skill, assignment, step):
        key = self._assignment_identity(assignment)
        if key not in self.part_release_horizons:
            remaining = {self._assignment_identity(a) for a in self.plan}
            remaining.difference_update(self.opened_parts)
            # Each remaining part receives its share of the actual unused
            # steps. The final part retains a finite release/retract reserve.
            deadline = step + max(0, 1200 - step) // max(1, len(remaining))
            self.part_release_horizons[key] = deadline
        skill.part_release_step = self.part_release_horizons[key]

    def _handoff_released_recovery(self, obs, state):
        """Spend the remaining budget on another eligible part after a failed retry."""
        if self.grip < 0.8 or float(obs["proprio"]["gripper"]) < 0.8:
            return False
        assignment = state["requested"] or state["assignment"]
        if assignment is None:
            return False
        if not self._next_part(
            obs, state["skill"], assignment, released_unresolved=True
        ):
            return False
        self.opened_parts.add(self._assignment_identity(assignment))
        self.step_recovery = None
        self.route = "learned"
        self.reason = "released_unresolved_part_handoff"
        self.part_transitions[-1]["recovery_handoff"] = True
        return True

    def _next_part(self, obs, finished, assignment, *, released_unresolved=False):
        """Resume the existing observed plan after an open and retract."""
        if self.grip < 0.8 or float(obs["proprio"]["gripper"]) < 0.8:
            return False
        if not released_unresolved and (
            not finished.done
            and finished.reason != "final_released_placement_unverified"
        ):
            return False
        if self.family_clauses is not None and self.family_active_clause is not None:
            return self._next_family_clause(obs, finished, assignment)
        for other in sorted(self.plan, key=lambda a: (a.order, -a.confidence)):
            key = self._assignment_identity(other)
            if (
                other.source_class == assignment.source_class
                or key in self.opened_parts
            ):
                continue
            if (
                other.support_class is not None
                or self._assignment_goal(other, False) is None
            ):
                # Stacked placements require a new measurement of their support.
                return False
            # Reuse only the prior for the remaining part. GenericSkill starts
            # in localize and requires a fresh identity/pose fit before contact.
            self.active = other
            self.skill = GenericSkill(other, obs["step"], self.command.copy())
            self.skill.retry = self.retry
            self.followup = self.stopped = self.pending = self.incident = None
            self.followup_misses = 0
            self.localizing_since = None
            self.part_transitions.append(
                {
                    "step": int(obs["step"]),
                    "from": assignment.source_class,
                    "to": other.source_class,
                    "verified_visually": bool(
                        not released_unresolved and finished is not None and finished.done
                    ),
                }
            )
            self._remember_assignment(other)
            return True
        return False

    def _execute(self, obs, *, already_fresh=False):
        saved, assignment = self.skill, self.active
        if saved is None:
            return self._queue_step_recovery(obs, "missing_active_skill")
        saved.step_limit, saved.act_limit_s = 1200, ACT_LIMIT_S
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
        if isinstance(saved, GenericSkill) and assignment is not None:
            self._set_part_horizon(saved, assignment, int(obs["step"]))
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
            if (
                assignment is not None
                and saved.grip >= 0.8
                and (after.get("releases") or saved.done)
            ):
                self.opened_parts.add(self._assignment_identity(assignment))
                if self._next_part(obs, saved, assignment):
                    return self._execute(obs)
                if self.family_clauses is not None and self.family_active_clause is None:
                    # The completed bounded attempt already opened and retracted.
                    # Do not resume/re-pick it when another clause cannot resolve.
                    self.skill = self.active = None
                    self.route = "learned"
                    return result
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
        wrist = self.current.get("wrist", {})
        cues = wrist.get("recovery_cues", ())
        if (cues and self.grip >= .8 and self.active is None
                and 0 <= int(obs["step"]) - wrist.get("observation_step", -100) <= 24):
            from kinematics import wrist_camera

            cue = max(cues, key=lambda row: row["confidence"])
            box = np.asarray(cue["box_xyxy"], dtype=float)
            uv = (box[:2] + box[2:]) / 2
            _, axes, focal = wrist_camera(obs["proprio"])
            bearing = axes[:2, 0] * (uv[0] - 320) / focal - axes[:2, 1] * (uv[1] - 180) / focal
            length = np.linalg.norm(bearing)
            if np.isfinite(bearing).all() and length > 1e-6:
                dx, dy = .020 * bearing / length
                self.selected_evidence = "yoloe_calibrated_camera_reacquisition"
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

    def _remember_archived_laydown(self, obs):
        """Preserve a known M16 laydown prior and observed bore across abstention."""
        from .generic_skills import BOLTS

        policy = self.archived.original
        leaf = self._archive_leaf()
        if (
            not getattr(policy, "fixture", False)
            or getattr(policy, "active_name", None) != "smaller_bolt_to_hole"
            or leaf is None
            or getattr(leaf, "reason", None) != "unable_to_reacquire_after_regrasp"
        ):
            return
        xy = np.asarray(getattr(leaf, "target", ()), dtype=float)
        hole = np.asarray(getattr(leaf, "hole", ()), dtype=float)
        if xy.shape != (2,) or hole.shape != (2,):
            return
        if type(leaf).__name__ == "ClearanceBoltSkill" and not leaf.regrasped:
            # The clearance wrapper restores its old target after abstention.
            # Recover the commanded landing prior, never treat it as a new fit.
            offset = getattr(leaf, "offset", None)
            xy = xy + (np.zeros(2) if offset is None else offset)
            xy = xy + 0.105 * np.array([np.cos(leaf.heading), np.sin(leaf.heading)])
        self.archived_recovery_prior = {
            "source": np.r_[xy, TABLE_Z + BOLTS["bolt_m16x50"][3]],
            "target": np.r_[hole, leaf.top],
        }
        self._archived_laydown_assignment()

    def _archived_laydown_assignment(self):
        from .goal_assignment import Assignment

        if self.archived_recovery_prior is None or self.transform is None:
            return None
        rotation, translation = self.transform
        source = rotation.T @ (self.archived_recovery_prior["source"] - translation)
        target = rotation.T @ (self.archived_recovery_prior["target"] - translation)
        if not np.isfinite(source).all() or not np.isfinite(target).all():
            return
        assignment = Assignment(
            "bolt_m16x50", tuple(source), "bore_m16", tuple(target),
            "inserted", 0.55, 0, evidence="locked_rgb",
        )
        if (
            self._assignment_goal(assignment, True) is not None
            and self._assignment_goal(assignment, False) is not None
        ):
            self.archived_recovery_assignment = assignment
            self._remember_assignment(assignment)
            return assignment
        return None

    def _ring_grip_proposal(self, obs, leaf, phase, proposal):
        """Maintain a measured pinch around a thin ring through transport."""
        if phase == "close" and (self.legacy_tick - leaf.stage_step >= 12):
            measured = float(obs["proprio"]["gripper"])
            if 0.19 < measured < 0.75 and not hasattr(leaf, "carry_opening"):
                # A fully closed setpoint presses on the thin edge of the ring.
                # Use its measured width with a small squeeze once seated.
                leaf.carry_opening = max(0.0, measured - 0.015)
                leaf.carry_episode = self.episode
        if phase not in {"close", "lift", "transfer", "release"}:
            leaf.__dict__.pop("carry_opening", None)
            return proposal
        opening = getattr(leaf, "carry_opening", None)
        if opening is None or getattr(leaf, "carry_episode", None) != self.episode:
            return proposal
        rows = proposal.get("actions", [proposal])
        updated = [dict(row, gripper=opening) if row["gripper"] == 0.0 else row for row in rows]
        if proposal.get("type") == "action_chunk":
            return dict(proposal, actions=updated)
        return updated[0]

    def _reacquire_loose_ring(self, obs):
        """Reacquire a slipped ring from current images while the hand is clear."""
        leaf = self._archive_leaf()
        if leaf is None or not hasattr(leaf, "use_chromatic_rim"):
            return
        phase = leaf.stage
        step = int(obs["step"])
        pose = obs["proprio"]
        # After a successful transfer the environment stops sending requests.
        # Observe only after a settling interval, or a closed, empty grasp.
        completed = phase == "finished" and self.legacy_tick - leaf.stage_step >= 12
        lost_grip = phase == "transfer" and float(pose["gripper"]) < 0.18
        if not (completed or lost_grip) or self.act_seconds > ACT_LIMIT_S - 5:
            return
        if getattr(leaf, "ring_retry_episode", None) != self.episode:
            leaf.ring_retry_episode = self.episode
            leaf.ring_retry_after = 0
        if step < leaf.ring_retry_after:
            return
        leaf.ring_retry_after = step + 40
        try:
            self._observe(obs, all_views=True)
        except LocalizationBudgetExhausted:
            return
        if any(self.current.get(role, {}).get("observation_step") != step
               for role in ("wrist", "left", "right")):
            return
        part = _localize(self.current).get("washer_m33")
        if self.transform is None or part is None or len(part.views) < 2:
            return
        rotation, shift = self.transform
        point = rotation @ np.asarray(part.xyz) + shift
        if (not np.isfinite(point).all() or not -0.020 < point[2] - TABLE_Z < 0.030
                or np.linalg.norm(point[:2] - leaf.tray) < 0.045):
            return
        point[2] = TABLE_Z + 0.0025
        overhead = point + [0, 0, 0.219]
        if not reachable(point) or not reachable(overhead):
            return
        # The archived wrist rim fit must independently confirm the pickup
        # before its next descent. Reinitialize the time in the leaf's clock.
        leaf.target = point[:2].copy()
        leaf.refined = False
        leaf.stage = "approach"
        leaf.stage_step = self.legacy_tick
        self.selected_evidence = "fresh_multiview_ring_after_release"
        self.targets.pop(("archived", type(leaf).__name__, "pickup"), None)

    def _held_nut_wrist_error(self, leaf, state, obs, probe, expected):
        from .generic_skills import _camera
        from .nut_rim import SEATED_NUTS, flat_nut_rim

        proprio = obs["proprio"]
        actual = _rotation(proprio)
        if (
            getattr(leaf, "pose", None) != "lying"
            or actual[2, 2] > -0.98
            or not 0.08 < float(proprio["gripper"]) < 0.75
        ):
            self.nut_refinement["reason"] = "held_flat_pose_not_confirmed"
            return None
        camera = _camera("wrist", self.current["wrist"], probe.registration, proprio)
        fit = flat_nut_rim(
            self.current_bgr.get("wrist"), camera, expected, "nut_m30",
            support_z=expected[2] - SEATED_NUTS["nut_m30"][0] / 2,
        )
        if fit is None or fit.residual_m > 0.0015:
            self.nut_refinement["reason"] = "held_wrist_rim_occluded_or_inconsistent"
            return None
        local_error = actual.T @ (fit.center - expected)
        if np.linalg.norm(local_error) > 0.012:
            self.nut_refinement["reason"] = "rim_outside_known_jaw_vicinity"
            return None
        previous = state.get("wrist_rim")
        palm = np.asarray(proprio["ee_pos"])
        state["wrist_rim"] = {
            "step": int(obs["step"]), "error": local_error.copy(), "palm": palm.copy()
        }
        self.nut_refinement["wrist_rim_residual_m"] = float(fit.residual_m)
        self.nut_refinement["wrist_held_error_m"] = local_error.tolist()
        if (
            previous is None
            or not 0 < obs["step"] - previous["step"] <= 24
            or np.linalg.norm(palm - previous["palm"]) < 0.001
            or np.linalg.norm(local_error - previous["error"]) > 0.0015
        ):
            self.nut_refinement["reason"] = "waiting_for_independent_wrist_rim_confirmation"
            return None
        self.nut_refinement["held_support"] = "two_current_calibrated_wrist_rims"
        return actual @ ((local_error + previous["error"]) / 2)

    def _refine_archived_nut(self, obs):
        """Correct a still-held M30 nut using two current independent side views."""
        from .goal_assignment import Assignment

        leaf = self._archive_leaf()
        if (
            leaf is None
            or type(leaf).__name__ != "NutSkill"
            or leaf.stage != "lower"
            or self.grip >= 0.8
            or self.act_seconds >= ACT_LIMIT_S - 10
        ):
            return
        release_z = leaf.top_z + leaf.held[2] + 0.0128 + 0.005
        ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
        if (
            abs(ee[2] - release_z) > 0.040
            or np.linalg.norm(ee[:2] - leaf.place_xy) > 0.025
        ):
            return
        step = int(obs["step"])
        state = getattr(leaf, "placement_refinement", None)
        if state is None:
            state = leaf.placement_refinement = {
                "start": step,
                "last_step": step - 16,
                "original_xy": np.asarray(leaf.place_xy).copy(),
                "observations": 0,
                "corrections": 0,
            }
        if (
            step - state["start"] > 32
            or step - state["last_step"] < 16
            or state["observations"] >= 3
        ):
            return
        state["last_step"] = step
        state["observations"] += 1
        self.nut_refinement = {
            "step": step,
            "observations": state["observations"],
            "corrections": state["corrections"],
            "total_shift_m": (leaf.place_xy - state["original_xy"]).tolist(),
        }
        try:
            self._observe(obs, all_views=True)
        except LocalizationBudgetExhausted:
            return
        if not all(
            self.current.get(role, {}).get("observation_step") == step
            for role in ("wrist", "left", "right")
        ):
            self.nut_refinement["reason"] = "triplet_not_current"
            return
        registration = self.transform
        if registration is None:
            from fixture.perception import fixture_targets
            from kinematics import rz
            from .goal_assignment import SEATS

            seats = fixture_targets(obs)
            if seats is None:
                self.nut_refinement["reason"] = "fixture_not_registered"
                return
            rotation = rz(seats["fixture_yaw"])
            translation = np.r_[seats["hole_xy"], seats["top_z"]] - rotation @ np.asarray(
                SEATS["bore_m16"]
            )
            registration = rotation, translation
            self.nut_refinement["registration"] = "calibrated_optical_goal_fixture"
        else:
            self.nut_refinement["registration"] = "learned_fixture"
        rotation, translation = registration
        mouth = np.r_[leaf.pocket, leaf.top_z]
        target = rotation.T @ (mouth - translation)
        assignment = Assignment(
            "nut_m30", tuple(target), "hex_m30", tuple(target),
            "inserted", 1.0, 0,
        )
        probe = GenericSkill(assignment, step, self.command)
        probe.registration = registration
        probe.resumed_alignment = True
        probe.stage = "align"
        probe.observation_step = step
        probe.held = np.asarray(leaf.held).copy()
        expected = np.asarray(obs["proprio"]["ee_pos"]) + _rotation(
            obs["proprio"]
        ) @ probe.held
        rows = [
            probe._held_error(role, self.current[role], obs["proprio"], expected, side=True)
            for role in ("left", "right")
        ]
        if any(row is None for row in rows):
            held_error = self._held_nut_wrist_error(leaf, state, obs, probe, expected)
            if held_error is None:
                return
        else:
            if (
                np.linalg.norm(rows[0][1] - rows[1][1]) < 0.05
                or np.linalg.norm((rows[0][0] - rows[1][0])[:2]) > 0.004
            ):
                self.nut_refinement["reason"] = "independent_views_disagree"
                return
            held_error = (rows[0][0] + rows[1][0]) / 2
            self.nut_refinement["held_support"] = "two_current_registered_sides"
        seat_bias = probe._side_destination_bias(self.current, obs["proprio"])
        if seat_bias is None:
            self.nut_refinement["reason"] = "pocket_not_confirmed_from_both_sides"
            return
        self.nut_refinement["pocket_support"] = ["left", "right"]
        self.nut_refinement["pocket_bias_m"] = seat_bias.tolist()
        self.nut_refinement["held_error_m"] = held_error.tolist()
        error = seat_bias - held_error[:2]
        if not np.isfinite(error).all() or np.linalg.norm(error) > 0.012:
            self.nut_refinement["reason"] = "correction_outside_bound"
            return
        desired = state["original_xy"] + error
        error = desired - np.asarray(leaf.place_xy)
        error *= min(1.0, 0.002 / max(1e-9, np.linalg.norm(error)))
        proposed = np.asarray(leaf.place_xy) + error
        if np.linalg.norm(proposed - state["original_xy"]) > 0.006:
            return
        leaf.place_xy = proposed
        state["corrections"] += 1
        state["last_correction_m"] = error.tolist()
        self.nut_refinement.update(
            reason="calibrated_multiview_correction",
            corrections=state["corrections"],
            last_correction_m=error.tolist(),
            total_shift_m=(leaf.place_xy - state["original_xy"]).tolist(),
        )

    def _sync_archive(self):
        policy = self.archived.original
        if self.archived.goal is None:
            if getattr(policy, "fixture", False):
                policy.command = self.command.copy()
            leaf = self._archive_leaf()
            if leaf is not None and hasattr(leaf, "command"):
                leaf.command = self.command.copy()

    def _archive_part_budget(self, obs):
        """Reserve equal physical-step shares for the native fixture sequence."""
        policy = self.archived.original
        if not getattr(policy, "fixture", False):
            return None
        for record in policy.finished:
            name = record.get("skill")
            if name is not None:
                self.archive_served_parts.add(name)
        leaf = getattr(policy, "active", None)
        if leaf is None:
            return None
        if leaf.done or leaf.failed:
            self.archive_served_parts.add(policy.active_name)
            return None
        step = int(obs["step"])
        key = (len(policy.finished), policy.active_name)
        if key not in self.archive_allowances:
            start = self.legacy_origin if not policy.finished else step
            self.archive_allowances[key] = {
                "end": start + (1200 - start) // (len(policy.pending) + 1)
            }
        state = self.archive_allowances[key]
        if ("opening" in state and state.get("released_leaf") is not leaf
                and not state.get("extra_attempt") and 1200 - step >= 64
                and all(isinstance(name, str) and name in self.archive_served_parts
                        for name in policy.pending)):
            # All other requested parts have had their turn. A freshly activated
            # primitive can now spend the unused episode time on this deferred
            # part, once. Its first attempt's elapsed deadline does not apply.
            state = self.archive_allowances[key] = {"end": 1200, "extra_attempt": True}
        remaining = state["end"] - step
        if "start" not in state:
            # A primitive already opening or retracting can complete its native
            # handoff. The latest deadline still applies if it stalls there.
            finishing = leaf.stage in {"open", "release", "retreat", "finished", "done"}
            if remaining > (12 if finishing else 64):
                return None
            ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
            clearance = min(max(ee[2] + 0.030, TABLE_Z + 0.290), 0.32)
            state.update(start=step, backoff=np.r_[ee[:2], clearance], observed=False)
        ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
        self.archive_manual_step = True
        self.last_phase = "part_budget_backoff"
        self.reason = None
        if step - state["start"] < 20 and remaining > 20 and ee[2] < state["backoff"][2] - 0.008:
            return self._recovery_motion(obs, state["backoff"], self.grip)
        if not state["observed"]:
            try:
                self._observe(obs, all_views=True)
            except LocalizationBudgetExhausted:
                pass
            state["observed"] = True
        target_xy = getattr(leaf, "place_xy", None)
        if target_xy is None:
            target_xy = getattr(leaf, "hole", None)
        if self.grip < 0.8 and target_xy is not None and remaining > 14:
            target = np.r_[target_xy, max(ee[2], state["backoff"][2])]
            if reachable(target) and np.linalg.norm(ee[:2] - target[:2]) > 0.008:
                self.last_phase = "part_budget_best_approach"
                return self._recovery_motion(obs, target, self.grip)
        self.last_phase = "part_budget_release"
        opened_at = state.setdefault("opening", step)
        if step - opened_at >= 6 or remaining <= 5:
            leaf.failed, leaf.reason, leaf.stage = True, "budget_release_unverified", "finished"
            state["released_leaf"] = leaf
            self.archive_served_parts.add(policy.active_name)
        return hold(1.0, min(4, max(1, remaining)))

    def _guard_archived_fixture(self, obs):
        from fixture.perception import _fixture
        from kinematics import rz

        leaf = self._archive_leaf()
        if leaf is None:
            return None
        stage = getattr(leaf, "stage", None)
        if stage == "release" and getattr(leaf, "clear_release_key", None) == (
            self.episode, getattr(leaf, "stage_step", None)
        ):
            return "clear_release"
        tray_bolt = hasattr(leaf, "lean") and hasattr(leaf, "tray")
        fixture_bolt = getattr(leaf, "hole", None) is not None
        if not ((tray_bolt and stage in {"lower", "release"}) or
                (fixture_bolt and stage in {"approach", "descend", "retry"})):
            leaf.fixture_contact_risk = False
            return None
        registration = _fixture(obs["goal"]["wrist"])
        if registration is None:
            return None
        origin, yaw = registration
        pose = obs["proprio"]
        ee = np.asarray(pose["ee_pos"])
        rot = _rotation(pose)
        leaf.fixture_contact_risk = jaws_above_block(
            ee[:2], rot[:, 1], origin, rz(yaw)[:2, :2], float(pose["gripper"])
        )
        if not leaf.fixture_contact_risk:
            return None
        if fixture_bolt and stage == "descend":
            # The open jaws cannot reach a tabletop fastener through the deck.
            # Abstention feeds the finite lift, three-view fit and retry route.
            if ee[2] <= TABLE_Z + 0.115 + 0.133 + 0.015:
                return leaf.stop("fixture_blocks_open_jaws")
        if tray_bolt and np.linalg.norm(ee[:2] - leaf.tray) <= 0.020:
            # Once aligned over the tray, release above the adjacent raised
            # face if either follower overlaps it. Keep the release waypoint at
            # the same clearance while the jaws open.
            if stage == "lower" and ee[2] <= TABLE_Z + 0.115 + 0.133 + 0.025:
                leaf.stage, leaf.stage_step = "release", self.legacy_tick
            if leaf.stage == "release":
                leaf.clear_release_key = (self.episode, leaf.stage_step)
                return "clear_release"
        return None

    def _archive_action(self, obs):
        if self.legacy_origin is None:
            self._start_archive(obs)
        fixture_action = None
        self.archive_manual_step = False
        if self.legacy_tick > 0 and self.archived.goal is None:
            budget_action = self._archive_part_budget(obs)
            if budget_action is not None:
                return budget_action
            fixture_action = self._guard_archived_fixture(obs)
            if isinstance(fixture_action, dict):
                self.last_phase, self.reason = "failed", "fixture_blocks_open_jaws"
                return fixture_action
            self._reacquire_loose_ring(obs)
            self._refine_archived_nut(obs)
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
        if fixture_action == "clear_release":
            # Preserve the archive's release/retreat clock; cancel only its
            # stale downward joint target while opening above the raised face.
            result = hold(1.0, len(result.get("actions", [result])))
            self._sync_archive()
        diag = self.archived.diagnostics()
        self.last_phase = str(diag.get("stage") or "archive").split("/")[-1]
        self.reason = diag.get("reason")
        if self.last_phase == "failed" and self.archived.goal is None:
            self._remember_archived_laydown(obs)
        return result

    def _learned_action(self, obs):
        self.stopped = None
        self.learned_passes += 1
        if self.family_clauses is not None and self.skill is None:
            result = self._ground_family_clause(obs)
            if result is None:
                return self._queue_step_recovery(obs, "independent_clause_unresolved")
        else:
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
        # A completed controlled laydown followed by a verified new pose fit
        # starts a second pickup. Preserve jump checks within each pickup.
        pickup = "regrasp" if getattr(leaf, "regrasped", False) else "pickup"
        return ("archived", type(leaf).__name__, pickup), np.r_[xy, TABLE_Z]

    def _learned_geometry(self):
        a = self.active
        if a is None or self.transform is None:
            return None, None, None
        pickup = self.last_phase in PICKUP_PHASES
        point = a.source_xyz if pickup else a.target_xyz
        reason = "low_confidence" if a.confidence < 0.5 else None
        part = None
        if pickup:
            part = _localize(self.current).get(a.source_class)
            if part is not None and part.confidence >= 0.5:
                if np.linalg.norm(np.asarray(point) - part.xyz) > JUMP_M:
                    reason = "geometry_disagrees"
                point = part.xyz
        rotation, translation = self.transform
        base_point = rotation @ point + translation
        skill = self.skill
        fitted_pickup = a.source_class.startswith(("washer_", "nut_"))
        if (
            pickup
            and fitted_pickup
            and a.confidence >= 0.5
            and isinstance(skill, GenericSkill)
            and skill.assignment is a
            and skill.name == a.source_class
            and skill.stage in PICKUP_PHASES
            and skill.pose is not None
            and skill.pose.mode == "flat"
        ):
            # A missing triangulation can follow a valid flat pickup as the hand
            # occludes one camera. Preserve the active skill's supported base-
            # frame fit, with current mask confirmation and a finite expiry.
            fitted = np.asarray(skill.pose.center, dtype=float)
            if fitted.shape == (3,) and np.isfinite(fitted).all():
                if np.linalg.norm(fitted - base_point) > JUMP_M:
                    reason = "geometry_disagrees"
                step = int(skill.observation_step or 0)
                identity = self._assignment_identity(a)
                previous = getattr(skill, "bounded_pickup_fit", None)
                current_views = sum(
                    view.get("observation_step") == step
                    and any(
                        detection["class_name"] == a.source_class
                        and detection["confidence"] >= 0.5
                        for detection in view.get("detections", ())
                    )
                    for view in self.current.values()
                )
                supported = (
                    part is not None and part.confidence >= 0.5 and current_views >= 2
                )
                if not supported:
                    from .generic_skills import _camera, _find

                    for role, view in self.current.items():
                        palm = np.asarray(view.get("observation_palm", ()), dtype=float)
                        if (
                            view.get("observation_step") != step
                            or palm.shape != (7,)
                            or not np.isfinite(palm).all()
                        ):
                            continue
                        camera = _camera(
                            role,
                            view,
                            skill.registration or self.transform,
                            {"ee_pos": palm[:3], "ee_quat": palm[3:]},
                        )
                        match = (
                            None
                            if camera is None
                            else _find(view, camera, a.source_class, fitted, 0.024)
                        )
                        if match is not None and match[1]["confidence"] >= 0.5:
                            supported = True
                            break
                if supported and reason != "geometry_disagrees":
                    skill.bounded_pickup_fit = {
                        "identity": identity,
                        "center": fitted.copy(),
                        "step": step,
                    }
                    base_point = fitted
                elif (
                    previous is not None
                    and previous["identity"] == identity
                    and np.linalg.norm(previous["center"] - fitted) < CONSISTENT_M
                    and 0 <= step - previous["step"] <= 40
                ):
                    base_point = fitted
                elif reason is None:
                    reason = "pickup_fit_unconfirmed"
        return (
            (a.source_class, a.seat_name, "pickup" if pickup else "place"),
            base_point,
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
        if self.family_clauses is not None:
            # The original archive is not clause-aware and could replay a part.
            return self._unavailable(obs, "independent_clause_unresolved")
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

    def _family_clause_skill(self, obs, assignment):
        """Fit the real pickup and independently solve pickup/destination IK."""
        from .generic_skills import PAD_CENTER, PAD_TIP, BLOCK_HEIGHT, UP, _pose_solution

        if self._assignment_goal(assignment, False) is None:
            return None
        rotation, translation = self.transform
        source_prior = rotation @ np.asarray(assignment.source_xyz) + translation
        if (not np.isfinite(source_prior).all() or source_prior[2] < TABLE_Z - 0.035
                or not reachable(source_prior + [0.0, 0.0, 0.035])):
            return None
        skill = GenericSkill(assignment, obs["step"], self.command.copy())
        skill.registration = self.transform
        skill.prior = source_prior
        if not skill._source(self.current, obs["proprio"]):
            return None
        # Flat-part fitting already validates actual masks at the supported
        # table height. Check its measured fitted pickup, not a biased centroid
        # below the table, without relaxing the execution workspace boundary.
        if skill.pose is None or not reachable(skill.pose.center):
            return None
        skill.assignment = replace(assignment, source_xyz=tuple(
            rotation.T @ (skill.pose.center - translation)
        ))
        reach = PAD_TIP - 0.002 if skill.kind == "washer" else PAD_CENTER
        pickup = skill.grasp - skill.grasp_rotation @ np.array([0., 0., reach]) + UP * 0.065
        pickup[2] = max(pickup[2], self.transform[1][2] + BLOCK_HEIGHT + PAD_TIP + 0.022)
        destination = self._assignment_goal(assignment, False) + UP * (PAD_TIP + 0.08)
        source_q = _pose_solution(self.command, pickup, skill.grasp_rotation)
        if source_q is None or _pose_solution(source_q, destination, skill.grasp_rotation) is None:
            return None
        return skill

    def _ground_family_clause(self, obs):
        """Use only a fresh, uniquely resolved independent family after abstention."""
        from .family_clause import independent_family_clauses, resolve_independent_clauses

        if (self.transform is None or self.goals is None or self.grip < 0.8
                or float(obs["proprio"].get("gripper", 0.0)) < 0.8
                or self.act_seconds >= ACT_LIMIT_S - 5):
            return None
        if self.family_clauses is None:
            if self.plan or not self.family_complete_abstained or ordinary_request(obs["instruction"]):
                return None
            spec = independent_family_clauses(obs["instruction"])
        else:
            spec = self.family_clauses
        if spec is None or any(
            self.current.get(role, {}).get("observation_step") != int(obs["step"])
            or self.current.get(role, {}).get("camera_from_fixture") is None
            for role in ("wrist", "left", "right")
        ):
            return None
        current = _localize(self.current)
        for index, assignment in resolve_independent_clauses(
            spec, self.current, self.goals,
            attempted=self.family_attempted, confirmed=self.family_confirmed,
        ):
            source = current.get(assignment.source_class)
            if source is None or source.confidence < 0.60 or len(source.views) < 2:
                continue
            if placement_state(assignment, current, self.goal_parts or {}) == "satisfied":
                # A newly observed already-seated part needs no manipulation.
                self.family_confirmed[index] = assignment
                continue
            skill = self._family_clause_skill(obs, assignment)
            if skill is None:
                if spec.ordered:
                    return None
                continue
            assignment = skill.assignment
            self.family_clauses = spec
            self.family_attempted.add(index)
            self.family_active_clause = index
            self.plan = tuple(self.family_confirmed.values()) + (assignment,)
            self.active, self.skill = assignment, skill
            self.skill.retry = self.retry
            pending_count = len(spec.clauses) - len(self.family_confirmed) - len(self.family_attempted) + 1
            self.part_release_horizons[self._assignment_identity(assignment)] = (
                int(obs["step"]) + max(0, 1200 - int(obs["step"])) // max(1, pending_count)
            )
            self.family_evidence.append({"clause_index": index, "source": assignment.source_class,
                "seat": assignment.seat_name, "step": int(obs["step"]),
                "source_views": len(source.views), "ik_standoffs_verified": True})
            self._remember_assignment(assignment)
            self.route = "learned"
            self._commit_recovery(obs, "independent_family_clause", skill.prior)
            return self._execute_recovery(obs)
        return None

    def _next_family_clause(self, obs, finished, assignment):
        """Reobserve a synchronized triplet after release, then resolve remaining text."""
        index = self.family_active_clause
        self.family_active_clause = None
        self.active = self.skill = None
        self.followup = self.stopped = self.pending = self.incident = None
        self.followup_misses = 0
        self.localizing_since = None
        if self.act_seconds >= ACT_LIMIT_S - 5:
            return False
        start = self.localization_clock()
        try:
            # A single post-release tracking observation per attempted clause.
            # It still spends the real /act budget after semantic localization.
            TrainedGenericPolicy._observe(self, obs, all_views=True)
            self._stamp_current_views(obs, all_views=True)
            self.last_observation_step = int(obs["step"])
            self.tracking_side_step = int(obs["step"])
        finally:
            self.tracking_seconds += self.localization_clock() - start
        current = _localize(self.current)
        if finished is not None and finished.done and placement_state(
            assignment, current, self.goal_parts or {}
        ) == "satisfied":
            self.family_confirmed[index] = assignment
        self.plan = tuple(self.family_confirmed.values())
        self.family_evidence.append({"released_clause": index, "step": int(obs["step"]),
            "visually_confirmed": index in self.family_confirmed, "all_three_reobserved": True})
        result = self._ground_family_clause(obs)
        if result is None:
            return False
        # _execute's caller will emit the new skill's idempotently cached action.
        self.part_transitions.append({"step": int(obs["step"]),
            "from": assignment.source_class, "to": self.active.source_class,
            "verified_visually": index in self.family_confirmed,
            "independent_family_clause": True})
        return True

    def _grounded_recovery(self, obs):
        from .locked_primitives import fixture_sequence, locked_skill, tray_sequence

        if self.transform is None:
            return None
        independent = self._ground_family_clause(obs)
        if independent is not None:
            return independent
        if self.family_clauses is not None:
            return None
        current = _localize(self.current)
        completed = tuple(
            a
            for a in self.plan
            if placement_state(a, current, self.goal_parts or {}) == "satisfied"
        )
        pending = [a for a in self.plan if a not in completed]
        required = None
        if pending and re.search(r"\bthen\b", obs["instruction"], re.IGNORECASE):
            first_order = min(a.order for a in pending)
            required = {
                self._assignment_identity(a) for a in pending if a.order == first_order
            }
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
            if not self._sequence_matches_goal(sequence, obs):
                continue
            if (
                required is not None
                and self._assignment_identity(sequence.assignment) not in required
            ):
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
            if (
                required is not None
                and self._assignment_identity(assignment) not in required
            ):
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
        if self.last_phase == "finished" and self.reason == "placement_unverified":
            # A completed release needs a short settling window. If practice
            # still requests actions after it, reacquire from the new views.
            if not hasattr(self, "_settling_since") or self._settling_since[0] != self.episode:
                self._settling_since = (self.episode, self.legacy_tick)
            return self.legacy_tick - self._settling_since[1] >= 24
        self._settling_since = (self.episode, self.legacy_tick)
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
            self.route = "learned"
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
        obs["instruction"] = execution_instruction(obs["instruction"])
        step = int(obs["step"])
        if step in self.history:
            return self.history[step]
        self.last_guard = None
        start = monotonic()
        if self.act_seconds >= ACT_LIMIT_S:
            # Continue responding within the 60-second portal budget. Do not
            # start a new detection, descent or unverified drop in the reserve.
            self.last_phase = "budget_reserve"
            self.history[step] = hold(self.grip, min(16, max(1, 1200 - step)))
            return self.history[step]
        previous_phase = self.last_phase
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
        planned_count = len(proposal.get("actions", [proposal]))
        archived = self.route == "archived" and self.pending is None
        phase = previous_phase if previous_phase not in {"start", None} else self.last_phase
        carry_limited = False
        leaf = self._archive_leaf() if archived and self.archived.goal is None else None
        if leaf is not None and hasattr(leaf, "use_chromatic_rim"):
            proposal = self._ring_grip_proposal(obs, leaf, phase, proposal)
        if leaf is not None and phase == "transfer" and hasattr(leaf, "use_chromatic_rim"):
            # Bound tangential travel from the beginning of the transfer.
            # The thin ring can slip well before the hand reaches the tray.
            proposal, carry_limited = limit_carry_speed(proposal, self.command, 0.18)
        if (isinstance(self.skill, GenericSkill) and self.skill.stage == "descend"
                and self.skill.grasp is not None and len(self.plan) > 1
                and proposal.get("type") == "action_chunk" and len(proposal["actions"]) > 2):
            # Two steps per proprioceptive update while well above the fitted
            # grasp. Four steps would divide the same 2 mm target-lead allowance
            # over twice the duration. The exact swept speed/lead checks still
            # apply to every row, including for a stationary or obstructed arm.
            reach = 0.131 if self.skill.kind == "washer" else 0.1146
            pickup_palm = self.skill.grasp - self.skill.grasp_rotation[:, 2] * reach
            if obs["proprio"]["ee_pos"][2] - pickup_palm[2] > 0.035:
                proposal = dict(proposal, actions=proposal["actions"][:2])
                if "chunk_len" in proposal:
                    proposal["chunk_len"] = 2
        contact_limited = False
        if archived:
            proposal, contact_limited = limit_archived_contact(
                proposal, self.command, np.asarray(obs["proprio"]["joint_pos"]), phase, leaf
            )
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
            if self.archive_manual_step:
                self.archived.original.expected = self.legacy_tick
                self.archived.original.opening = self.grip
                self._sync_archive()
            if len(actions) != planned_count:
                # The archive accepted a longer proposal. Keep its next request
                # and timeout clock on the number of steps actually emitted.
                if self.archived.goal is not None:
                    self.archived.expected = self.legacy_tick
                elif self.archived.original.fixture:
                    self.archived.original.expected = self.legacy_tick
                else:
                    self.archived.original.baseline.next_step = self.legacy_tick
            if guard_reason or carry_limited or contact_limited or len(actions) != planned_count or self.legacy_origin != 0:
                self._sync_archive()
        elif self.skill is not None:
            self.skill.sync_command(self.command)
        self.history[step] = response
        self.act_seconds += monotonic() - start + TRANSPORT_ALLOWANCE_S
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
            "text_plan": self.text_plan.as_dict() if getattr(self, "text_plan", None) else None,
            "reason": self.reason,
            "motion_guard": self.last_guard,
            "guard_reobservations": self.recovery_count,
            "goal_seats": getattr(self, "goal_seats", {}),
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
            "part_transitions": list(self.part_transitions),
            "nut_refinement": self.nut_refinement,
            "family_clause": {"active": self.family_active_clause,
                "attempted": sorted(self.family_attempted),
                "confirmed": sorted(self.family_confirmed), "evidence": list(self.family_evidence)}
                if self.family_clauses is not None else None,
        }
