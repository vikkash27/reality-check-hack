"""One observation-only episode controller for all trained entrant tasks."""

from __future__ import annotations

import base64
import copy
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from kinematics import HOME, TABLE_Z, arm, servo
from rc_sdk.policy import Policy

from .generic_skills import BOLTS, FLAT_PARTS, POCKET_DEPTH, TRAY_INNER, GenericSkill
from .goal_assignment import (
    _ambiguous_classes,
    _fit_rays,
    _localize,
    _standing_supported,
    infer_assignments,
)
from .perception import KEYPOINT_NAMES, Perception
from .safety import ObservableMotionGuard, target_in_workspace
from .servo import RetryBudget, fixture_to_base

ROLES = ("wrist", "left", "right")
PICKUP_STAGES = frozenset(
    {
        "detect",
        "localize",
        "observe",
        "reobserve",
        "retry",
        "orient",
        "approach",
        "descend",
        "close",
        "grasp",
        "head_approach",
        "head_descend",
        "head_close",
        "push_approach",
        "push_down",
    }
)

STEP_LIMIT = 1050
ACT_LIMIT_S = 55.0
MAX_SCAN_POSES = 4
VIEW_MOTION = ((0.0, 0.0), (0.0, -0.07), (0.08, 0.0), (0.0, 0.07))
TRANSPORT_ALLOWANCE_S = 0.023


def hold(grip, steps=16):
    action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": float(grip)}
    return {"type": "action_chunk", "actions": [action] * steps}


def decode(encoded):
    if not isinstance(encoded, str):
        raise TypeError("camera image must be a base64 JPEG")
    image = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError("invalid camera JPEG")
    return image


def _standing(part, name):
    return name.startswith("bolt_") and _standing_supported(
        part, int(name.split("x")[1]) / 1000
    )


def registration_quality(registration):
    return (
        (registration["inliers"], -registration["reprojection_rmse_px"])
        if registration is not None
        else (0, float("-inf"))
    )


def placement_state(assignment, current, goals):
    """Require clearly associated parts and comparable geometry before completion."""
    if assignment.evidence in {"instruction", "locked_rgb"}:
        return instruction_placement_state(assignment, current)
    part = current.get(assignment.source_class)
    goal = goals.get(assignment.source_class)
    if part is None or goal is None or min(part.confidence, goal.confidence) < 0.4:
        return "uncertain"
    delta = part.xyz - goal.xyz
    is_tray = assignment.seat_name == "tray"
    if np.linalg.norm(delta[:2]) > (0.020 if is_tray else 0.010):
        return "unsatisfied"
    if abs(delta[2]) > (0.018 if is_tray else 0.012):
        return "unsatisfied"
    if assignment.target_pose == "standing_on_head" and not _standing(
        part, assignment.source_class
    ):
        return "uncertain"
    support_name = assignment.support_class
    if support_name is not None:
        support = current.get(support_name)
        goal_support = goals.get(support_name)
        if (
            support is None
            or goal_support is None
            or min(support.confidence, goal_support.confidence) < 0.4
        ):
            return "uncertain"
        relation_error = (part.xyz - support.xyz) - (goal.xyz - goal_support.xyz)
        if np.linalg.norm(relation_error[:2]) > 0.010 or abs(relation_error[2]) > 0.012:
            return "unsatisfied"
        if assignment.seat_name.startswith("on:") and not _standing(
            support, support_name
        ):
            return "uncertain"
    return "satisfied"


def instruction_placement_state(assignment, current):
    """Verify a grounded instruction target using observed settled part geometry."""
    name = assignment.source_class
    part = current.get(name)
    if part is None or part.confidence < 0.55:
        return "uncertain"
    target = np.asarray(assignment.target_xyz)
    seat = assignment.seat_name
    expected_z = target[2]
    tolerance_z = 0.010
    if seat == "tray":
        if not np.all(part.xyz[:2] > TRAY_INNER[0]) or not np.all(
            part.xyz[:2] < TRAY_INNER[1]
        ):
            return "unsatisfied"
        if name in BOLTS:
            length, _, _, head_radius = BOLTS[name]
            if assignment.target_pose == "standing_on_head":
                if not _standing(part, name):
                    return "unsatisfied"
                expected_z += length / 2
                tolerance_z = 0.025
            else:
                expected_z += head_radius
                tolerance_z = 0.016
        else:
            half_thickness = FLAT_PARTS[name][0] / 2
            expected_z += half_thickness
            # The tray wall can hide the bottom of a thick nut. Its visible
            # centroid may approach either face even when the nut is seated.
            tolerance_z = max(tolerance_z, half_thickness)
        return (
            "satisfied"
            if abs(part.xyz[2] - expected_z) <= tolerance_z
            else "unsatisfied"
        )
    if np.linalg.norm(part.xyz[:2] - target[:2]) > 0.010:
        return "unsatisfied"

    support_name = assignment.support_class
    if support_name is not None:
        support = current.get(support_name)
        if support is None or support.confidence < 0.55:
            return "uncertain"
        if np.linalg.norm(support.xyz[:2] - target[:2]) > 0.012:
            return "unsatisfied"
        if seat.startswith("on:"):
            if not _standing(support, support_name):
                return "unsatisfied"
        elif abs(support.xyz[2] - target[2]) > 0.016:
            return "unsatisfied"
    if seat.startswith("bore_") and name in BOLTS:
        expected_z += BOLTS[name][1] / 2
        if support_name in FLAT_PARTS:
            expected_z += FLAT_PARTS[support_name][0]
    elif not seat.startswith("on:"):
        expected_z += FLAT_PARTS[name][0] / 2 - POCKET_DEPTH.get(seat, 0.0)
    return (
        "satisfied" if abs(part.xyz[2] - expected_z) <= tolerance_z else "unsatisfied"
    )


class TrainedGenericPolicy(Policy):
    """Decode learned observations, execute, verify geometric progress and replan."""

    def load(self):
        from .locked_primitives import require_frozen_assets

        weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        require_frozen_assets(weights)
        self.perception = self._load_perception(weights)
        self.perception.warmup()
        self.locked_primitives = True
        self.episode = None

    def _load_perception(self, weights):
        return Perception(weights, require_production=True)

    def _reset(self, episode):
        self.episode = episode
        self.command = HOME.copy()
        self.grip = 1.0
        self.history = {}
        self.current = {}
        self.current_bgr = {}
        self.goal_bgr = {}
        self.goals = None
        self.goal_parts = None
        self.side_registrations = {}
        self.plan = ()
        self.transform = None
        self.transform_quality = None
        self.skill = None
        self.active = None
        self.retry = RetryBudget(step_limit=STEP_LIMIT, act_limit_s=ACT_LIMIT_S)
        self.act_seconds = 0.0
        self.safety_modified = 0
        self.completed = 0
        self.last_log = None
        self.stopped = None
        self.matches = 0
        self.scan_idx = 0
        self.scan_start = None
        self.scan_origin = None
        self.followup = None
        self.followup_misses = 0
        self.reason = None
        self.first_movement_step = None
        self.replans = 0
        self.last_locked = False
        self.localized_sources = []
        self.visible_seats = []
        self.supplemented_current = {}
        self.supplemented_goals = {}
        self.using_fixture_supplement = False
        self.fixture_sequence_considered = False
        self.fresh_free_space_registration = False
        self.free_space_obstacles = None
        self.motion_guard = ObservableMotionGuard()
        self.last_pickup = None
        self.pending_pickup = None
        self.motion_guard_reason = None
        self.proposal_assignment = None
        self.proposal_snapshot = None
        self.proposal_stage = ""

    def _observe(self, obs, *, all_views):
        set_observation = getattr(self.perception, "set_observation", None)
        if set_observation is not None:
            set_observation(
                {
                    key: obs[key]
                    for key in ("episode_id", "step", "images", "goal", "proprio")
                }
            )
        if self.goals is None:
            self.goal_bgr = {role: decode(obs["goal"][role]) for role in ROLES}
            self.goals = {
                role: self.perception.predict(self.goal_bgr[role], role)
                for role in ROLES
            }
            self.side_registrations = {
                role: self.goals[role]["camera_from_fixture"] for role in ROLES[1:]
            }
        active_roles = ROLES if all_views else ("wrist",)
        self.fresh_free_space_registration = False
        current_registrations = {}
        for role in active_roles:
            self.current_bgr[role] = decode(obs["images"][role])
            self.current[role] = self.perception.predict(self.current_bgr[role], role)
            current_registrations[role] = self.current[role]["camera_from_fixture"]
            if role == "wrist":
                continue
            # Side cameras and fixture share a fixed pose across current and goal
            # within the same episode. Reuse the strongest registration per camera.
            candidate = self.current[role]["camera_from_fixture"]
            previous = self.side_registrations[role]
            if registration_quality(candidate) > registration_quality(previous):
                self.side_registrations[role] = candidate
                self.goals[role]["camera_from_fixture"] = candidate
                self.goal_parts = None
            self.current[role]["camera_from_fixture"] = self.side_registrations[role]
        if self.goal_parts is None:
            self.goal_parts = _localize(self.goals)
        wrist = self.current["wrist"]
        transform = fixture_to_base(wrist, obs["proprio"])
        if transform is None:
            return
        rotation, translation = transform
        registration = wrist["camera_from_fixture"]
        if rotation[2, 2] < 0.93 or abs(translation[2] - TABLE_Z) > 0.03:
            return
        quality = registration_quality(registration)
        if self.transform is not None:
            _, prior_translation = self.transform
            if np.linalg.norm(prior_translation - translation) > 0.035:
                return
        if self.transform_quality is None or quality > self.transform_quality:
            self.transform = transform
            self.transform_quality = quality

        # Fast travel requires current calibrations for all three cameras,
        # independently consistent with the transforms used to localize the parts.
        self.fresh_free_space_registration = (
            all_views
            and all(
                actual is not None
                and actual["inliers"] >= 6
                and actual["reprojection_rmse_px"] <= 2.0
                and np.linalg.norm(
                    actual["translation"]
                    - self.current[role]["camera_from_fixture"]["translation"]
                )
                <= 0.01
                and np.linalg.norm(
                    actual["rotation"]
                    - self.current[role]["camera_from_fixture"]["rotation"]
                )
                <= 0.025
                for role, actual in current_registrations.items()
            )
            and (
                np.linalg.norm(self.transform[1] - translation) <= 0.01
                and np.linalg.norm(self.transform[0] - rotation) <= 0.025
            )
        )

    def _observed_obstacles(self, parts, assignment):
        """Bound every visible part only with current, unambiguous multi-view geometry."""
        if not self.fresh_free_space_registration or self.proposal_stage not in (
            "approach",
            "head_approach",
            "retreat",
        ):
            return None
        if (
            self.proposal_stage == "retreat"
            and placement_state(assignment, parts, self.goal_parts or {}) != "satisfied"
        ):
            return None
        if _ambiguous_classes(self.current) or not parts:
            return None
        expected = {
            d["class_name"]
            for v in (self.goals or {}).values()
            for d in v["detections"]
            if d["class_name"] != "fixture"
        }
        if expected != set(parts):
            return None
        for view in self.current.values():
            for det in view["detections"]:
                name = det["class_name"]
                if name != "fixture" and (
                    name not in parts
                    or not 0.5 <= det["confidence"] <= 1.0
                    or np.count_nonzero(det["mask"]) < 12
                ):
                    return None
        rotation, translation = self.transform
        obstacles = []
        for name, part in parts.items():
            fit = _fit_rays(part.views)
            if len(part.views) < 2 or fit is None or fit[1].max() > 0.010:
                return None
            # Use the full part diagonal, even if the mask centroid is on an end.
            if name in BOLTS:
                length, _, _, head = BOLTS[name]
                radius = np.hypot(length, 2 * head)
            elif name in FLAT_PARTS:
                height, radius, _ = FLAT_PARTS[name]
                radius = np.hypot(height, 2.4 * radius)
            else:
                return None
            center = rotation @ part.xyz + translation
            if not target_in_workspace(center):
                return None
            obstacles.append((center, radius))
        return obstacles

    def _stop(self, reason):
        self.stopped = reason
        return hold(self.grip)

    def _scan(self, obs, reason):
        """Move the camera a short distance relative to its current optical vantage."""
        self.reason = reason
        if self.grip < 0.8:
            return self._stop("reobserve_while_holding")
        if self.scan_origin is None:
            position, orientation, _ = arm(self.command)
            self.scan_origin = (
                position,
                float(np.arctan2(orientation[1, 0], orientation[0, 0])),
            )
            self.scan_start = obs["step"]
        if self.scan_idx >= MAX_SCAN_POSES:
            return self._stop(reason)
        origin, heading = self.scan_origin
        raise_by = max(0.025, TABLE_Z + 0.30 - origin[2])
        offsets = (*VIEW_MOTION[self.scan_idx], raise_by)
        target = origin + offsets
        q = self.command.copy()
        position, _, _ = arm(q)
        if (
            np.linalg.norm(position - target) < 0.012
            or obs["step"] - self.scan_start > 30
        ):
            self.scan_idx += 1
            self.scan_start = obs["step"]
            return hold(1.0, 4)
        rows = []
        for _ in range(4):
            change = np.clip(0.55 * servo(q, target, heading), -0.018, 0.018)
            q += change
            rows.append(
                {"type": "joint_delta", "values": change.tolist(), "gripper": 1.0}
            )
        return {"type": "action_chunk", "actions": rows}

    def _clear_scan(self):
        self.scan_origin = None
        self.scan_start = None
        self.scan_idx = 0

    def _infer(self, obs, **kwargs):
        plan = infer_assignments(obs["instruction"], self.current, self.goals, **kwargs)
        if plan or not self.current_bgr:
            return plan
        plan = infer_assignments(
            obs["instruction"],
            self.current,
            self.goals,
            current_images=self.current_bgr,
            goal_images=self.goal_bgr,
            proprio=obs["proprio"],
            **kwargs,
        )
        if (
            plan
            or self.transform is None
            or not getattr(self, "locked_primitives", False)
        ):
            return plan
        from .locked_primitives import observed_fixture_parts

        self.supplemented_current, self.supplemented_goals = observed_fixture_parts(
            obs, self.transform
        )
        if not self.supplemented_goals:
            return []
        plan = infer_assignments(
            obs["instruction"],
            self.current,
            self.goals,
            supplemental_current=self.supplemented_current,
            supplemental_goals=self.supplemented_goals,
            **kwargs,
        )
        if plan:
            self.using_fixture_supplement = True
        return [
            replace(assignment, evidence="locked_rgb")
            if assignment.source_class in self.supplemented_goals
            else assignment
            for assignment in plan
        ]

    def _choose(self, obs):
        self._observe(obs, all_views=True)
        current = _localize(self.current)
        if self.using_fixture_supplement:
            from .locked_primitives import observed_fixture_parts

            self.supplemented_current, _ = observed_fixture_parts(obs, self.transform)
            current = self.supplemented_current | current
            self.goal_parts = self.supplemented_goals | self.goal_parts
        self.localized_sources = sorted(current)
        visible_seats = set()
        for view in self.current.values():
            points = view.get("fixture_keypoints")
            if view.get("camera_from_fixture") is not None and points is not None:
                visible_seats.update(
                    KEYPOINT_NAMES[i] for i in range(4, 14) if points[i, 2] >= 0.5
                )
        self.visible_seats = sorted(visible_seats)
        if (
            self.transform is not None
            and not self.fixture_sequence_considered
            and getattr(self, "locked_primitives", False)
        ):
            from .locked_primitives import fixture_sequence

            self.fixture_sequence_considered = True
            sequence = fixture_sequence(obs, self.command, self.transform, current)
            if sequence is not None:
                self.plan = sequence.assignments
                self.active = sequence.assignment
                self.skill = sequence
                self.skill.retry = self.retry
                self.reason = "dispatch_observed_fixture_sequence"
                return self._execute(obs, already_fresh=True)
        if not self.plan:
            self.plan = tuple(self._infer(obs))
            if self.using_fixture_supplement:
                current = self.supplemented_current | current
                self.goal_parts = self.supplemented_goals | self.goal_parts
                self.localized_sources = sorted(current)
        if self.transform is None:
            return self._scan(obs, "unresolved_fixture_registration")
        if not self.plan:
            if not current:
                return self._scan(obs, "unresolved_source_pose")
            if not self.visible_seats:
                return self._scan(obs, "unresolved_seat_evidence")
            return self._scan(obs, "unresolved_semantic_plan")
        progress = {
            a.source_class: placement_state(a, current, self.goal_parts)
            for a in self.plan
        }
        if self.followup is not None:
            state = progress[self.followup]
            if state != "satisfied":
                self.followup_misses += 1
                if self.followup_misses < 3:
                    self.reason = "waiting_for_released_placement_evidence"
                    return hold(self.grip, 4)
                if not self.retry.request(obs["step"], self.act_seconds):
                    return self._stop("unverified_placement_retry_budget")
                self.replans += 1
            else:
                self.completed += 1
            self.followup = None
            self.followup_misses = 0
        if all(state == "satisfied" for state in progress.values()):
            self.reason = "confirming_observed_scene_match"
            self.matches += 1
            if self.matches >= 2 and obs["proprio"]["gripper"] > 0.8:
                return self._stop("observed_scene_match")
            return hold(self.grip, 4)
        self.matches = 0
        pending = sorted(self.plan, key=lambda a: (a.order, -a.confidence))
        for assignment in pending:
            state = progress[assignment.source_class]
            if state == "satisfied":
                continue
            source = current.get(assignment.source_class)
            if state != "unsatisfied" or source is None:
                return self._scan(obs, "unresolved_part_pose")
            support = assignment.support_class
            target_xyz = assignment.target_xyz
            refreshed_assignment = assignment
            if (
                support is not None
                and progress.get(support, "satisfied") != "satisfied"
            ):
                continue
            if assignment.evidence == "instruction":
                verified = [
                    a for a in self.plan if progress[a.source_class] == "satisfied"
                ]
                refreshed = self._infer(obs, completed=verified)
                candidate = next(
                    (a for a in refreshed if a.source_class == assignment.source_class),
                    None,
                )
                if candidate is None:
                    return self._scan(
                        obs, "instruction_landmarks_or_source_unconfirmed"
                    )
                if (
                    candidate.seat_name,
                    candidate.target_pose,
                    candidate.support_class,
                ) != (
                    assignment.seat_name,
                    assignment.target_pose,
                    assignment.support_class,
                ):
                    return self._scan(obs, "instruction_relation_changed")
                refreshed_assignment = candidate
                target_xyz = candidate.target_xyz
            elif support is not None:
                observed_support, goal_support = (
                    current.get(support),
                    self.goal_parts.get(support),
                )
                if (
                    observed_support is None
                    or goal_support is None
                    or min(observed_support.confidence, goal_support.confidence) < 0.4
                ):
                    return self._scan(obs, "unresolved_live_support_pose")
                displacement = observed_support.xyz - goal_support.xyz
                if (
                    np.linalg.norm(displacement[:2]) > 0.012
                    or abs(displacement[2]) > 0.018
                ):
                    return self._scan(obs, "support_does_not_match_goal")
                if assignment.seat_name.startswith("on:"):
                    if not _standing(observed_support, support):
                        return self._scan(obs, "support_not_confirmed_upright")
                    target_xyz = tuple(np.asarray(target_xyz) + displacement)
            self._clear_scan()
            self.active = replace(
                refreshed_assignment,
                source_xyz=tuple(source.xyz),
                target_xyz=target_xyz,
                confidence=min(refreshed_assignment.confidence, source.confidence),
            )
            if assignment.evidence == "instruction":
                self.plan = tuple(
                    self.active
                    if part.source_class == self.active.source_class
                    else part
                    for part in self.plan
                )
            self.reason = "dispatch_observed_unsatisfied_assignment"
            self.skill = None
            if getattr(self, "locked_primitives", False):
                from .locked_primitives import locked_skill

                protect_pocket = any(
                    a.seat_name == "hex_m30" and progress[a.source_class] == "satisfied"
                    for a in self.plan
                )
                self.skill = locked_skill(
                    self.active, self.command, obs, self.transform, protect_pocket
                )
            if self.skill is None:
                self.skill = GenericSkill(self.active, obs["step"], self.command.copy())
            # Both the skill's immediate recovery and the episode's replan
            # spend from the same physical retry budget.
            self.skill.retry = self.retry
            return self._execute(obs, already_fresh=True)
        return self._scan(obs, "unresolved_support_dependency")

    def _execute(self, obs, *, already_fresh=False):
        self.last_locked = getattr(self.skill, "locked_motion", False)
        if not already_fresh:
            # Locked executors also require fresh stock RGB/proprio each step.
            self._observe(obs, all_views=True)
        self.proposal_snapshot = (
            self.skill,
            copy.deepcopy(self.skill.__dict__),
            self.followup,
            self.followup_misses,
            self.replans,
            self.stopped,
            copy.deepcopy(self.retry.__dict__),
            self.active,
        )
        response = self.skill.act(
            obs, self.current, self.transform, act_seconds=self.act_seconds
        )
        # A locked sequence may hand over to its next leaf inside this call.
        # Bind evidence to the assignment that actually produced the proposal.
        if hasattr(self.skill, "assignment"):
            self.active = self.skill.assignment
        self.proposal_assignment = self.active
        self.proposal_stage = str(getattr(self.skill, "stage", ""))
        self.reason = self.skill.reason
        if self.skill.failed:
            grip = float(self.skill.grip)
            if grip < 0.8:
                self.stopped = "skill_failed_holding:" + str(self.skill.reason)
            elif not self.retry.request(obs["step"], self.act_seconds):
                self.stopped = "skill_retry_budget:" + str(self.skill.reason)
            else:
                self.replans += 1
            self.skill = None
            self.active = None
        elif self.skill.done:
            self.followup = self.active.source_class
            self.skill = None
            self.active = None
        return response

    def _motion_evidence(self, assignment, descending):
        """Gate only task-relevant masks; retain all clutter for collision checks."""
        relevant = {assignment.source_class}
        if assignment.support_class:
            relevant.add(assignment.support_class)
        if relevant & _ambiguous_classes(self.current):
            return "ambiguous_target_mask_reobserve"
        strong = {}
        counts = dict.fromkeys(relevant, 0)
        for role, view in self.current.items():
            detections = [
                d for d in view.get("detections", ()) if d["confidence"] >= 0.5
            ]
            strong[role] = dict(view, detections=detections)
            if view.get("camera_from_fixture") is not None:
                for name in relevant:
                    if any(
                        d["class_name"] == name and np.count_nonzero(d["mask"]) >= 12
                        for d in detections
                    ):
                        counts[name] += 1
        fixture_views = sum(
            view.get("camera_from_fixture") is not None
            and view.get("fixture_keypoints") is not None
            and np.count_nonzero(np.asarray(view["fixture_keypoints"])[:, 2] >= 0.5)
            >= 6
            for view in strong.values()
        )
        if fixture_views < 2:
            return "low_fixture_confidence_reobserve"
        parts = _localize(strong)
        for name in relevant:
            if (
                name == assignment.source_class
                and (assignment.source_class, assignment.seat_name)
                not in self.motion_guard.last_targets
                and name in parts
                and np.linalg.norm(parts[name].xyz - np.asarray(assignment.source_xyz))
                > 0.05
            ):
                return "source_identity_disagrees_reobserve"
            if counts[name] < 1:
                return "low_mask_confidence_reobserve"
            if counts[name] >= 2:
                part = parts.get(name)
                fit = None if part is None else _fit_rays(part.views)
                if fit is None or fit[1].max() > 0.010:
                    return "inconsistent_multiview_reobserve"
            elif (
                descending
                or name == assignment.support_class
                or (assignment.source_class, assignment.seat_name)
                not in self.motion_guard.last_targets
            ):
                return "insufficient_multiview_reobserve"
        if self.proposal_stage in PICKUP_STAGES:
            source = parts.get(assignment.source_class)
            if source is None or counts[assignment.source_class] < 2:
                return "insufficient_multiview_reobserve"
            rotation, translation = self.transform
            observed = rotation @ np.asarray(source.xyz) + translation
            planned = rotation @ np.asarray(assignment.source_xyz) + translation
            if (
                not target_in_workspace(observed)
                or not target_in_workspace(planned)
                or min(observed[2], planned[2]) < TABLE_Z
            ):
                return "pickup_workspace_reobserve"
            key = (assignment.source_class, assignment.seat_name)
            reference = planned
            if self.last_pickup is not None and self.last_pickup[0] == key:
                reference = self.last_pickup[1]
            if np.linalg.norm(observed - reference) > self.motion_guard.jump_m:
                return "pickup_jump_reobserve"
            if np.linalg.norm(planned - observed) > self.motion_guard.jump_m:
                return "pickup_identity_disagrees_reobserve"
            self.pending_pickup = (key, observed.copy())
        self.free_space_obstacles = self._observed_obstacles(parts, assignment)
        return None

    def act(self, obs):
        started = monotonic()
        if self.episode != obs["episode_id"]:
            self._reset(obs["episode_id"])
        step = obs["step"]
        if step in self.history:
            return self.history[step]
        self.last_locked = False
        self.proposal_assignment = None
        self.proposal_snapshot = None
        self.pending_pickup = None
        self.free_space_obstacles = None
        try:
            if self.stopped:
                proposal = hold(self.grip)
            elif step >= STEP_LIMIT or self.act_seconds >= ACT_LIMIT_S:
                proposal = self._stop("episode_watchdog")
            elif self.skill is not None:
                proposal = self._execute(obs)
            else:
                proposal = self._choose(obs)
            producing = self.proposal_assignment or self.active
            approach_point = None
            if producing is not None and self.transform is not None:
                stage = self.proposal_stage
                source_stage = stage in PICKUP_STAGES
                point = producing.source_xyz if source_stage else producing.target_xyz
                r, t = map(np.asarray, self.transform)
                if (
                    r.shape == (3, 3)
                    and t.shape == (3,)
                    and np.isfinite(r).all()
                    and np.isfinite(t).all()
                ):
                    approach_point = r @ np.asarray(point) + t
            response, target, modified, guard_reason, fatal = self.motion_guard.apply(
                proposal,
                self.command,
                obs,
                grip=self.grip,
                assignment=producing,
                transform=self.transform,
                evidence=self._motion_evidence,
                approach_point=approach_point,
                free_space_evidence=lambda: self.free_space_obstacles,
            )
            self.motion_guard_reason = guard_reason
            if guard_reason is None:
                if self.pending_pickup is not None:
                    self.last_pickup = self.pending_pickup
                elif producing is not None and self.proposal_stage not in PICKUP_STAGES:
                    self.last_pickup = None
            if guard_reason and self.proposal_snapshot is not None:
                (
                    skill,
                    state,
                    followup,
                    misses,
                    replans,
                    stopped,
                    retry,
                    prior_active,
                ) = self.proposal_snapshot
                skill.__dict__.clear()
                skill.__dict__.update(state)
                self.skill, self.active = skill, prior_active
                self.followup, self.followup_misses = followup, misses
                self.replans, self.stopped = replans, stopped
                self.retry.__dict__.clear()
                self.retry.__dict__.update(retry)
                self.skill.retry = self.retry
                if getattr(self.skill, "leaf", None) is not None:
                    self.skill.leaf.retry = self.retry
            if fatal:
                self.stopped = "observable_guard:" + guard_reason
            self.command = target
            self.grip = response["actions"][-1]["gripper"]
            self.safety_modified += modified
            if self.first_movement_step is None:
                for offset, action in enumerate(response["actions"]):
                    if any(action["values"]):
                        self.first_movement_step = step + offset
                        break
            if self.skill is not None:
                self.skill.sync_command(target)
        except (
            ValueError,
            KeyError,
            TypeError,
            cv2.error,
            np.linalg.LinAlgError,
        ) as exc:
            self.stopped = f"observation_or_action_error:{type(exc).__name__}:{exc}"
            measured = np.asarray(
                obs.get("proprio", {}).get("joint_pos", []), dtype=float
            )
            if measured.shape != (6,) or not np.isfinite(measured).all():
                measured = None
            response, target, modified, reason, _ = self.motion_guard._brake(
                self.command,
                measured,
                self.grip,
                "invalid_proposal_brake",
                True,
                self.motion_guard.last_transform,
            )
            self.command = target
            self.motion_guard_reason = reason
            self.safety_modified += modified
            if self.skill is not None:
                self.skill.sync_command(target)
        finally:
            self.act_seconds += monotonic() - started + TRANSPORT_ALLOWANCE_S
        self.history[step] = response
        diagnostic = self.diagnostics()
        signature = tuple(
            diagnostic[k]
            for k in (
                "phase",
                "part",
                "reason",
                "stop",
                "retries",
                "first_movement_step",
            )
        )
        if signature != self.last_log:
            print(json.dumps({"step": step, "diagnostics": diagnostic}), flush=True)
            if os.environ.get("RC_E_TRACE") == "1":
                print(
                    "RC_PHASE " + json.dumps({"step": step, **diagnostic}),
                    file=sys.stderr,
                    flush=True,
                )
            self.last_log = signature
        return response

    def diagnostics(self):
        return {
            "phase": str(self.skill.stage) if self.skill else "observe",
            "part": self.active.source_class if self.active else None,
            "reason": self.reason,
            "stop": self.stopped,
            "assignments": len(self.plan),
            "goal_seats": [f"{a.source_class}:{a.seat_name}" for a in self.plan],
            "assignment_evidence": [a.evidence for a in self.plan],
            "localized_sources": self.localized_sources,
            "visible_seat_landmarks": self.visible_seats,
            "locked_primitive": self.last_locked,
            "placements_verified": self.completed,
            "fixture_registered": self.transform is not None,
            "registered_views": [
                r
                for r, v in self.current.items()
                if v["camera_from_fixture"] is not None
            ],
            "detected_parts": {
                r: [
                    d["class_name"]
                    for d in v["detections"]
                    if d["class_name"] != "fixture"
                ]
                for r, v in self.current.items()
            },
            "first_movement_step": self.first_movement_step,
            "retries": self.retry.used,
            "replans": self.replans,
            "safety_modified_steps": self.safety_modified,
            "motion_guard": self.motion_guard_reason,
            "command_speed_limit_m_s": self.motion_guard.applied_speed_limit,
            "observed_tool_speed_m_s": self.motion_guard.observed_tool_speed,
            "tracking_error_proxy_m": self.motion_guard.tracking_error_m,
            "command_target_braking": self.motion_guard.braking,
            "force_contact_signal": "unavailable_in_stock_schema3",
            "act_seconds_estimate": round(self.act_seconds, 3),
        }
