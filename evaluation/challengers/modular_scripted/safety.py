"""Kinematic command guard using public UR geometry and measured-state margin."""

from __future__ import annotations

import math

import numpy as np
from kinematics import LINKS, X_TURNS, rx, rz

LOWER = np.array(
    [
        math.radians(-257),
        -2 * math.pi,
        math.radians(-159),
        -2 * math.pi,
        -2 * math.pi,
        -2 * math.pi,
    ]
)
UPPER = np.array(
    [
        math.radians(-79),
        2 * math.pi,
        math.radians(-31),
        2 * math.pi,
        2 * math.pi,
        2 * math.pi,
    ]
)


def origins(q):
    position, rotation = np.zeros(3), rz(math.pi)
    result = []
    for offset, turn, joint in zip(LINKS, X_TURNS, q):
        position = position + rotation @ offset
        rotation = rotation @ rx(turn * math.pi / 2) @ rz(joint)
        result.append(position.copy())
    result.append(position + rotation[:, 2] * 0.0244)
    return np.asarray(result)


def safe(q, previous):
    if not np.isfinite(q).all() or np.any(q < LOWER) or np.any(q > UPPER):
        return False
    points = origins(q)
    if np.any(points[:, 0] < -0.49) or np.any(points[:, 0] > 0.94):
        return False
    if np.any(points[:, 1] < -0.59) or np.any(points[:, 1] > 0.44):
        return False
    if np.any(points[:, 2] < -0.19):
        return False
    return np.linalg.norm(points[-1] - origins(previous)[-1]) / 0.05 <= 0.35


def guard(response, initial):
    target = np.asarray(initial, dtype=float).copy()
    rows = []
    modified = 0
    source = response["actions"] if response["type"] == "action_chunk" else [response]
    for action in source:
        delta = np.clip(np.asarray(action["values"], dtype=float), -0.04, 0.04)
        if delta.shape != (6,) or not np.isfinite(delta).all():
            raise ValueError("invalid generated joint increment")
        scale = 1.0
        while scale > 1 / 1024 and not safe(target + scale * delta, target):
            scale *= 0.5
        if not safe(target + scale * delta, target):
            scale = 0.0
        modified += int(scale != 1.0 or not np.array_equal(delta, action["values"]))
        applied = scale * delta
        target += applied
        rows.append(
            {
                "type": "joint_delta",
                "values": applied.tolist(),
                "gripper": float(np.clip(action["gripper"], 0, 1)),
            }
        )
    if not 1 <= len(rows) <= 16:
        raise ValueError("invalid generated chunk size")
    return {"type": "action_chunk", "actions": rows}, target, modified
