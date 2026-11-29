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

from .generic_skills import (
    BOLTS,
    FLAT_PARTS,
    POCKET_DEPTH,
    SEAT_KPT,
    TRAY_INNER,
    GenericSkill,
)
from .goal_assignment import (
    SEATS,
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
LOCALIZE_LIMIT = 15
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
        self.archived = False
        self.archived_tried = False
        self.archived_rows = []
        self.archived_next = None
        self.archived_done = set()
        self.localize_start = None
        self.localize_fallback_at = None
        self.recapture = None
        self.suspect_source = None
        self.registration_disagrees = False
        self.accepted_assignment = None
        self.recovery_steps = 0
        self.recovery_origin = None
        self.recovery_reason = None
        self._observed_packet = None
        self.archive_survey_step = None
        self.scan_remaining = 0
        self.accepted_at = None
        self.last_pickup = None
        self.pending_pickup = None
        self.motion_guard_reason = None
        self.proposal_assignment = None
        self.proposal_snapshot = None
        self.proposal_stage = ""

    def _observe(self, obs, *, all_views):
        token = (obs.get("episode_id"), obs.get("step"), all_views)
        if token == getattr(self, "_observed_packet", None):
            return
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
        self.registration_disagrees = False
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
            if (
                candidate is not None
                and previous is not None
                and np.linalg.norm(candidate["translation"] - previous["translation"])
                > self.motion_guard.jump_m
            ):
                self.registration_disagrees = True
                continue
            if self.recapture is not None and candidate is None:
                continue
            if registration_quality(candidate) > registration_quality(previous):
                self.side_registrations[role] = candidate
                self.goals[role]["camera_from_fixture"] = candidate
                self.goal_parts = None
            self.current[role]["camera_from_fixture"] = self.side_registrations[role]
        if self.goal_parts is None:
            self.goal_parts = _localize(self.goals)
        self._observed_packet = token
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
                self.registration_disagrees = True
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
            self.recovery_reason = "reobserve_while_holding"
            return hold(self.grip)
        if self.scan_origin is None:
            position, orientation, _ = arm(self.command)
            self.scan_origin = (
                position,
                float(np.arctan2(orientation[1, 0], orientation[0, 0])),
            )
            self.scan_start = obs["step"]
        if self.scan_idx >= MAX_SCAN_POSES:
            self.recovery_reason = reason
            self._clear_scan()
            return hold(self.grip)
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
        self.archived_done.update(
            name for name, state in progress.items() if state == "satisfied"
        )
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
                self.archived_done.add(self.followup)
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
        if self.archived and self.recapture is not None:
            self.archived_rows.clear()
        if self.archived and self.archived_rows and obs["step"] == self.archived_next:
            self.proposal_assignment = self.active
            self.proposal_stage = self.skill.stage
            self.archived_next += 1
            return self.archived_rows.pop(0)
        if self.archived:
            self.archived_rows.clear()
            self.skill.sync_command(self.command)
            survey = (
                self.archive_survey_step is None
                or obs["step"] - self.archive_survey_step >= 30
            )
            if (survey or self.recapture is not None) and hasattr(self, "perception"):
                # Archived leaves localize from the current raw RGB on their own
                # chunk clock. The trained heads can certify fast free space on
                # a fresh packet. Never carry that certificate to another tick.
                locked_transform = self.transform
                self._observe(obs, all_views=True)
                seen_transform = self.transform
                self.transform = locked_transform
                self.archive_survey_step = obs["step"]
                if (
                    seen_transform is None
                    or np.linalg.norm(seen_transform[1] - locked_transform[1]) > 0.010
                ):
                    self.fresh_free_space_registration = False
        elif not already_fresh:
            # Locked executors also require fresh stock RGB/proprio each step.
            self._observe(obs, all_views=True)
        if self.recapture is not None and not self.archived:
            self._refresh_pickup(obs)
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
        previous_active = self.active
        # A locked sequence may hand over to its next leaf inside this call.
        # Bind evidence to the assignment that actually produced the proposal.
        if hasattr(self.skill, "assignment"):
            self.active = self.skill.assignment
        self.proposal_assignment = self.active
        self.proposal_stage = str(getattr(self.skill, "stage", ""))
        self.reason = self.skill.reason
        if self.skill.failed and self.skill.reason in {
            "assigned_part_pose_unobserved",
            "no_reachable_vertical_transport_pose",
            "no_observed_clear_regrasp_site",
            "final_servo_evidence_lost",
        }:
            self.recovery_reason = self.skill.reason
            return hold(self.grip)
        if (
            self.last_locked
            and previous_active is not None
            and self.active != previous_active
        ):
            self.archived_done.add(previous_active.source_class)
        if self.skill.failed and self.skill.reason in {
            "locked_geometry_disagrees",
            "locked_primitive_unobserved",
            "unlocalized",
        }:
            self.recovery_reason = self.skill.reason
            return hold(self.grip)
        if self.archived and self.skill.failed:
            self.recovery_reason = self.skill.reason or "archived_localization_failed"
            return hold(self.grip)
        if self.archived:
            self.archived_rows = list(response["actions"][1:])
            self.archived_next = obs["step"] + 1
            return response["actions"][0]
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
        if self.archived:
            if (
                self.archive_survey_step == self.current_step
                and not self.registration_disagrees
            ):
                self.free_space_obstacles = self._observed_obstacles(
                    _localize(self.current), assignment
                )
            return self._archived_evidence(assignment)
        if self.registration_disagrees:
            return "registration_disagrees_reobserve"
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
                if self.transform is not None:
                    r, t = self.transform
                    self.suspect_source = r @ parts[name].xyz + t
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
            self.suspect_source = observed.copy()
            if np.linalg.norm(
                observed - reference
            ) > self.motion_guard.jump_m and not self._confirmed("source", observed):
                return "pickup_jump_reobserve"
            if np.linalg.norm(planned - observed) > self.motion_guard.jump_m:
                return "pickup_identity_disagrees_reobserve"
            self.pending_pickup = (key, observed.copy())
        self.free_space_obstacles = self._observed_obstacles(parts, assignment)
        return None

    def _bind_archive(self, obs, *, confirmed_source=None):
        from .locked_primitives import archived_localize

        if not getattr(self, "locked_primitives", False) or self.grip < 0.8:
            return False
        # Handoff only on the acquisition side of an operation. In particular
        # an opening command during release does not imply an empty gripper.
        if self.skill is not None and self.skill.stage not in PICKUP_STAGES:
            return False
        if (
            self.followup is not None
            or obs.get("proprio", {}).get("gripper", 0.0) < 0.8
        ):
            return False
        expected = self.active
        if expected is not None and expected.source_class in self.archived_done:
            expected = None
        result = archived_localize(obs, self.command, self.archived_done, expected)
        if result is None:
            return False
        skill, transform = result
        if confirmed_source is not None:
            rotation, translation = transform
            point = rotation @ np.asarray(skill.assignment.source_xyz) + translation
            # The archived locator returns a table reference while the trained
            # locator returns the part centre. Verify lateral identity independently.
            if (
                np.linalg.norm(point[:2] - confirmed_source[:2]) > 0.015
                or np.linalg.norm(point - confirmed_source) > self.motion_guard.jump_m
            ):
                return False
        self.skill, self.transform = skill, transform
        self.skill.retry = self.retry
        self.plan = getattr(self.skill, "assignments", (self.skill.assignment,))
        self.active = self.skill.assignment
        self.archived = True
        self.archived_rows.clear()
        self.localize_start = self.recovery_origin = None
        self.stopped = None
        return True

    def _archived_evidence(self, assignment):
        leaf = getattr(self.skill, "leaf", self.skill)
        if leaf is None or leaf.failed or leaf.bound is not True:
            return "locked_geometry_disagrees"
        source = (
            leaf.primitive.xy if leaf.operation == "pocket" else leaf.primitive.target
        )
        if source is None:
            return "archived_source_unobserved"
        world = np.r_[source, TABLE_Z]
        if not target_in_workspace(world):
            return "pickup_workspace_reobserve"
        if leaf.operation == "pocket":
            xy = leaf.primitive.pocket
        elif leaf.operation == "bore":
            xy = leaf.primitive.hole
        else:
            xy = leaf.primitive.tray
        r, t = self.transform
        seat = r @ np.asarray(assignment.target_xyz) + t
        if xy is None or not target_in_workspace(np.r_[xy, seat[2]]):
            return "target_workspace_reobserve"
        if np.linalg.norm(xy - seat[:2]) > self.motion_guard.jump_m:
            return "locked_geometry_disagrees"
        if self.proposal_stage in PICKUP_STAGES:
            key = (assignment.source_class, assignment.seat_name)
            self.suspect_source = world.copy()
            if (
                self.last_pickup is not None
                and self.last_pickup[0] == key
                and np.linalg.norm(world - self.last_pickup[1])
                > self.motion_guard.jump_m
                and not self._confirmed("source", world)
            ):
                return "pickup_jump_reobserve"
            self.pending_pickup = (key, world.copy())
        return None

    def _confirmed(self, field, point):
        prior = self.recapture.get(field) if self.recapture else None
        return prior is not None and np.linalg.norm(point - prior) <= 0.010

    def _seat_observed(self, assignment):
        if self.archived:
            # The leaf was rebound from this distinct packet's raw RGB.
            return self.recapture is not None and self.proposal_snapshot is not None
        index = SEAT_KPT.get(assignment.seat_name)
        if self.registration_disagrees or index is None:
            return False
        local = SEATS[assignment.seat_name]
        return (
            np.linalg.norm(np.asarray(assignment.target_xyz) - local) <= 0.010
            and sum(
                view.get("camera_from_fixture") is not None
                and view.get("fixture_keypoints") is not None
                and view["fixture_keypoints"][index, 2] >= 0.5
                for view in self.current.values()
            )
            >= 2
        )

    def _refresh_pickup(self, obs):
        # Independent, registered rays from the new observation must agree with
        # the first disputed measurement before a changed pickup can be rebound.
        if self.registration_disagrees or self.active is None or self.transform is None:
            return
        if self.recapture["reason"] not in {
            "pickup_jump_reobserve",
            "pickup_identity_disagrees_reobserve",
            "source_identity_disagrees_reobserve",
            "untrusted_target_reobserve",
        }:
            return
        if self.skill.stage not in PICKUP_STAGES or self.grip < 0.8:
            return
        parts = _localize(self.current)
        part = parts.get(self.active.source_class)
        if part is None or part.confidence < 0.5 or len(part.views) < 2:
            return
        fit = _fit_rays(part.views)
        r, t = self.transform
        source = r @ part.xyz + t
        if (
            fit is None
            or fit[1].max() > 0.010
            or not target_in_workspace(source)
            or source[2] < TABLE_Z
        ):
            return
        prior = r @ np.asarray(self.active.source_xyz) + t
        confirmed = self._confirmed("source", source)
        if not confirmed and (
            self.recapture["reason"] != "untrusted_target_reobserve"
            or np.linalg.norm(source - prior) > self.motion_guard.jump_m
        ):
            return
        confidence = self.active.confidence
        if confidence < 0.5:
            seat = SEATS.get(self.active.seat_name)
            if (
                seat is None
                or np.linalg.norm(np.asarray(seat) - self.active.target_xyz) > 0.010
            ):
                return
            confidence = part.confidence
        updated = replace(
            self.active, source_xyz=tuple(part.xyz), confidence=confidence
        )
        from .locked_primitives import FixtureSequence, LockedSkill

        if isinstance(self.skill, (FixtureSequence, LockedSkill)):
            # A locked primitive stores its own grasp coordinates. Its wrapper's
            # assignment alone cannot change them; rebuild from this packet.
            self._bind_archive(obs, confirmed_source=source)
            return
        self.active = self.skill.assignment = updated
        if isinstance(self.skill, GenericSkill):
            self.skill.prior = source.copy()
            self.skill.registration = self.transform
            self.skill.stage = "localize"
            self.skill.last_step = -1

    def _camera_recovery(self, obs):
        # Guard a small upward view change with the original grip. It is never
        # converted into a grasp, a release or a move toward an invalid target.
        self.reason = "active_view_recovery"
        self.archived_rows.clear()
        q = self.command
        palm, _, jac = arm(q)
        if self.recovery_origin is None:
            self.recovery_origin = palm.copy()
        goal = self.recovery_origin + np.array([0.0, 0.0, 0.045])
        twist = np.r_[np.clip(goal - palm, -0.002, 0.002), np.zeros(3)]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), twist)
        self.recovery_steps += 1
        transform = self.motion_guard.last_transform
        if transform is None and self.transform is not None:
            r, t = map(np.asarray, self.transform)
            if (
                r.shape == (3, 3)
                and t.shape == (3,)
                and np.isfinite(r).all()
                and np.isfinite(t).all()
            ):
                transform = self.transform
        return self.motion_guard.apply(
            {"type": "joint_delta", "values": delta.tolist(), "gripper": self.grip},
            q,
            obs,
            grip=self.grip,
            transform=transform,
            camera_retreat=True,
        )

    def _propose(self, obs):
        step = obs["step"]
        if self.stopped:
            return hold(self.grip)
        if step >= STEP_LIMIT or self.act_seconds >= ACT_LIMIT_S:
            return self._stop("episode_watchdog")
        if (
            self.recapture
            and self.archived
            and self.grip >= 0.8
            and self.skill.stage in PICKUP_STAGES
        ):
            self._bind_archive(obs)
        if self.archived and self.skill.done and not self.archived_rows:
            self.archived_done.add(self.active.source_class)
            return self._stop("archived_sequence_complete")
        if self.skill is None or self.skill.stage == "localize":
            if self.localize_start is None:
                self.localize_start = getattr(self.skill, "stage_step", step)
        else:
            self.localize_start = self.localize_fallback_at = None
        deadline = (
            self.localize_start is not None
            and step - self.localize_start >= LOCALIZE_LIMIT
        )
        if deadline or (self.skill is None and not self.archived_tried):
            if deadline and self.localize_fallback_at is None:
                self.localize_fallback_at = step
            self.archived_tried = True
            if self._bind_archive(obs):
                return self._execute(obs)
            if deadline:
                self.recovery_reason = "localization_deadline"
                return hold(self.grip)
        proposal = self._execute(obs) if self.skill is not None else self._choose(obs)
        if self.skill is not None and self.skill.stage == "localize":
            self.recovery_reason = (
                "localization_deadline" if deadline else "localization_unresolved"
            )
        elif deadline and self.proposal_assignment is None:
            self.recovery_reason = "localization_deadline"
        return proposal

    def _check_proposal(self, obs, proposal, *, retained=False):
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
        previous_target = None
        rebased_key = None
        if self.recapture is not None:
            ee = np.asarray(obs.get("proprio", {}).get("ee_pos", ()))
            if (
                ee.shape == (3,)
                and self.recapture["reason"] == "measured_pose_jump_reobserve"
                and self._confirmed("ee", ee)
            ):
                self.motion_guard.last_valid_ee = ee.copy()
            if (
                producing is not None
                and self.transform is not None
                and self.recapture["reason"] == "target_jump_reobserve"
            ):
                r, t = self.transform
                world = r @ np.asarray(producing.target_xyz) + t
                if (
                    target_in_workspace(world)
                    and self._confirmed("seat", world)
                    and self._seat_observed(producing)
                ):
                    rebased_key = (producing.source_class, producing.seat_name)
                    previous_target = self.motion_guard.last_targets.get(rebased_key)
                    self.motion_guard.last_targets[rebased_key] = world.copy()
        response, target, modified, guard_reason, _ = self.motion_guard.apply(
            proposal,
            self.command,
            obs,
            grip=self.grip,
            assignment=producing,
            transform=self.transform,
            evidence=(lambda *_: None) if retained else self._motion_evidence,
            approach_point=approach_point,
            free_space_evidence=None if retained else lambda: self.free_space_obstacles,
        )
        guard_reason = self.recovery_reason or guard_reason
        if guard_reason and rebased_key is not None:
            if previous_target is None:
                self.motion_guard.last_targets.pop(rebased_key, None)
            else:
                self.motion_guard.last_targets[rebased_key] = previous_target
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
        return response, target, modified, guard_reason

    def _can_use_last(self, proposal, reason, step):
        # A recent accepted estimate may support approach or continued carry
        # through brief occlusion. Never initiate descent, grasp, or release
        # from stale observations, or use it to overrule an actual conflict.
        if (
            reason
            not in {
                "low_mask_confidence_reobserve",
                "insufficient_multiview_reobserve",
                "low_fixture_confidence_reobserve",
            }
            or self.registration_disagrees
        ):
            return False
        if (
            self.accepted_at is None
            or step - self.accepted_at > 6
            or self.active != self.accepted_assignment
        ):
            return False
        if self.proposal_stage not in {
            "approach",
            "head_approach",
            "carry",
            "transfer",
            "lift",
        }:
            return False
        first = (
            proposal["actions"][0] if proposal["type"] == "action_chunk" else proposal
        )
        return abs(first["gripper"] - self.grip) < 1.0e-6 and self.transform is not None

    def act(self, obs):
        started = monotonic()
        if self.episode != obs["episode_id"]:
            self._reset(obs["episode_id"])
        step = obs["step"]
        if step in self.history:
            return self.history[step]
        self.current_step = step
        self.last_locked = False
        self.proposal_assignment = None
        self.proposal_snapshot = None
        self.pending_pickup = None
        self.free_space_obstacles = None
        try:
            self.recovery_reason = None
            self.suspect_source = None
            deadline_due = (
                self.localize_start is not None
                and self.localize_fallback_at is None
                and step - self.localize_start >= LOCALIZE_LIMIT
            )
            if (
                self.scan_remaining
                and not deadline_due
                and not self.stopped
                and step < STEP_LIMIT
                and self.act_seconds < ACT_LIMIT_S
            ):
                self.scan_remaining -= 1
                response, target, modified, self.motion_guard_reason, _ = (
                    self._camera_recovery(obs)
                )
            else:
                proposal = self._propose(obs)
                response, target, modified, guard_reason = self._check_proposal(
                    obs, proposal
                )
                producing = self.proposal_assignment or self.active
                if guard_reason and not self.stopped:
                    self.archived_rows.clear()
                    if (
                        self.recapture is None
                        and guard_reason != "localization_deadline"
                    ):
                        seat = None
                        if producing is not None and self.transform is not None:
                            r, t = self.transform
                            seat = r @ np.asarray(producing.target_xyz) + t
                        self.recapture = {
                            "reason": guard_reason,
                            "source": self.suspect_source,
                            "ee": np.asarray(obs.get("proprio", {}).get("ee_pos", ())),
                            "seat": seat,
                        }
                    else:
                        retained = self._can_use_last(proposal, guard_reason, step)
                        if retained:
                            # Replay the rolled-back leaf transaction to advance its
                            # actual stage and command together with the admitted row.
                            self.recovery_reason = None
                            proposal = self._execute(obs, already_fresh=True)
                            response, target, modified, guard_reason = (
                                self._check_proposal(obs, proposal, retained=True)
                            )
                        elif (
                            guard_reason != "localization_deadline"
                            and not self.archived
                            and self._bind_archive(obs)
                        ):
                            self.recovery_reason = None
                            proposal = self._execute(obs)
                            response, target, modified, guard_reason = (
                                self._check_proposal(obs, proposal)
                            )
                        if guard_reason:
                            response, target, modified, brake_reason, _ = (
                                self._camera_recovery(obs)
                            )
                            self.motion_guard_reason = brake_reason or guard_reason
                            self.scan_remaining = 2
                        self.recapture = None
                elif guard_reason is None:
                    self.recapture = None
                    self.recovery_steps = 0
                    self.recovery_origin = None
                    if (
                        producing is not None
                        and self.proposal_stage != "localize"
                        and np.any(np.abs(response["actions"][0]["values"]) > 1e-6)
                    ):
                        self.accepted_assignment = producing
                        self.accepted_at = step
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
            invalid_reason = f"observation_or_action_error:{type(exc).__name__}:{exc}"
            previous_recapture = self.recapture
            self.recapture = {"reason": invalid_reason}
            self.reason = invalid_reason
            self.archived_rows.clear()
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
            if previous_recapture is not None and measured is not None:
                response, target, modified, recovery_guard, _ = self._camera_recovery(
                    obs
                )
                reason = recovery_guard or invalid_reason
                self.scan_remaining = 2
                self.recapture = None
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
            "phase": "view_recovery"
            if self.reason == "active_view_recovery"
            else str(self.skill.stage)
            if self.skill
            else "observe",
            "archived_localizer": self.archived,
            "localize_start_step": self.localize_start,
            "localize_fallback_step": self.localize_fallback_at,
            "recapture_pending": self.recapture is not None,
            "view_recovery_steps": self.recovery_steps,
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
