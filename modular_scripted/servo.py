"""Bounded wrist feedback and released-placement evidence from contestant pixels."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np
from kinematics import on_plane, wrist_camera


def mask_center(detection):
    mask = np.asarray(detection["mask"], dtype=np.uint8)
    moments = cv2.moments(mask)
    if moments["m00"] < 20:
        return None
    return np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])


def fixture_to_base(prediction, proprio):
    registered = prediction.get("camera_from_fixture")
    if registered is None:
        return None
    eye, axes, _ = wrist_camera(proprio)
    base_from_camera = axes @ np.diag([1.0, -1.0, 1.0])
    rotation = base_from_camera @ np.asarray(registered["rotation"])
    translation = eye + base_from_camera @ np.asarray(registered["translation"])
    return rotation, translation


def part_position(detection, proprio, height_base):
    pixel = mask_center(detection)
    if pixel is None:
        return None
    point = on_plane(pixel, wrist_camera(proprio), height_base)[0]
    return point if np.isfinite(point).all() else None


class WristServo:
    """Last30mm servo. Never advance blind after repeated missing wrist evidence."""

    def __init__(self, max_correction_m=0.002, max_missing_calls=6):
        self.max_correction_m = max_correction_m
        self.max_missing_calls = max_missing_calls
        self.missing = 0
        self.corrections = 0
        self.last_error_m = None

    def correction(
        self,
        prediction,
        proprio,
        class_name,
        target_xy,
        object_height_base,
        distance_to_contact,
    ):
        if distance_to_contact > 0.030:
            return {
                "active": False,
                "correction": np.zeros(2),
                "blocked": False,
                "reason": "outside_final30mm",
            }
        choices = [d for d in prediction["detections"] if d["class_name"] == class_name]
        positions = [part_position(d, proprio, object_height_base) for d in choices]
        positions = [
            p
            for p in positions
            if p is not None and np.linalg.norm(p[:2] - target_xy) < 0.06
        ]
        if not positions or prediction.get("camera_from_fixture") is None:
            self.missing += 1
            return {
                "active": True,
                "correction": np.zeros(2),
                "blocked": self.missing >= self.max_missing_calls,
                "reason": "wrist_part_or_fixture_unobserved",
            }
        self.missing = 0
        point = min(positions, key=lambda p: np.linalg.norm(p[:2] - target_xy))
        error = np.asarray(target_xy) - point[:2]
        self.last_error_m = float(np.linalg.norm(error))
        correction = error * min(
            1.0, self.max_correction_m / max(1e-9, np.linalg.norm(error))
        )
        self.corrections += 1
        return {
            "active": True,
            "correction": correction,
            "blocked": False,
            "reason": "wrist_visual_feedback",
            "error_m": self.last_error_m,
        }


class PlacementEvidence:
    """Require released opening and stable fixture-relative placement over3views.

    This is visual evidence, not an organiser success signal. Occluded/ambiguous
    parts cannot be certified; the primary must observe again or retry.
    """

    def __init__(
        self, position_tolerance_m=0.003, stable_tolerance_m=0.0015, observations=3
    ):
        self.position_tolerance_m = position_tolerance_m
        self.stable_tolerance_m = stable_tolerance_m
        self.positions = deque(maxlen=observations)
        self.last_step = -1

    def update(self, step, prediction, proprio, class_name, target_xyz_base):
        if step <= self.last_step:
            return False
        self.last_step = step
        if proprio["gripper"] < 0.8 or prediction.get("camera_from_fixture") is None:
            self.positions.clear()
            return False
        choices = [d for d in prediction["detections"] if d["class_name"] == class_name]
        points = [part_position(d, proprio, target_xyz_base[2]) for d in choices]
        points = [
            p
            for p in points
            if p is not None
            and np.linalg.norm(p[:2] - target_xyz_base[:2]) < self.position_tolerance_m
        ]
        if len(points) != 1:
            self.positions.clear()
            return False
        # Express in registered fixture coordinates so wrist motion cannot mimic rest.
        transform = fixture_to_base(prediction, proprio)
        if transform is None:
            self.positions.clear()
            return False
        rotation, translation = transform
        self.positions.append(rotation.T @ (points[0] - translation))
        if len(self.positions) != self.positions.maxlen:
            return False
        return (
            float(
                np.max(
                    np.linalg.norm(
                        np.asarray(self.positions) - self.positions[-1], axis=1
                    )
                )
            )
            < self.stable_tolerance_m
        )


class RetryBudget:
    def __init__(
        self, attempts=2, step_limit=1200, reserve_steps=150, act_limit_s=60.0
    ):
        self.attempts = attempts
        self.step_limit = step_limit
        self.reserve_steps = reserve_steps
        self.act_limit_s = act_limit_s
        self.used = 0

    def request(self, step, act_seconds):
        if (
            self.used >= self.attempts
            or step + self.reserve_steps >= self.step_limit
            or act_seconds >= self.act_limit_s - 5
        ):
            return False
        self.used += 1
        return True
