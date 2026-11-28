"""Explicit custom embodiment slots for a private UR12e smoke.

These scales come from the event contract. They are a new task adapter that
needs training, and carry no assertion about the base model's learned slot
semantics. The application boundary must recheck safety before actuation.
"""

import numpy as np

MAX_JOINT_INCREMENT = 0.05
DIMENSION = 132
HORIZON = 40
EMBODIMENT = 10


def normalized_state(state):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all() or not 0 <= state[6] <= 1:
        raise ValueError(
            "Expected six measured joints in radians and measured gripper in [0,1]"
        )
    result = np.zeros((1, 1, DIMENSION), np.float32)
    result[0, 0, :6] = state[:6] / (2 * np.pi)
    result[0, 0, 6] = 2 * state[6] - 1
    return result


def normalized_targets(actions):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7 or not 1 <= len(actions) <= HORIZON:
        raise ValueError("Expected a contiguous 1..40 by seven action chunk")
    if (
        not np.isfinite(actions).all()
        or np.abs(actions[:, :6]).max() > MAX_JOINT_INCREMENT + 1e-6
    ):
        raise ValueError("Commanded-target increments exceed the event contract")
    if (actions[:, 6] < 0).any() or (actions[:, 6] > 1).any():
        raise ValueError("Gripper must contain absolute opening targets")
    target = np.zeros((1, HORIZON, DIMENSION), np.float32)
    mask = np.zeros_like(target)
    target[0, : len(actions), :6] = actions[:, :6] / MAX_JOINT_INCREMENT
    target[0, : len(actions), 6] = 2 * actions[:, 6] - 1
    mask[0, : len(actions), :7] = 1
    return target, mask


def legal_prefix(normalized, length=1):
    normalized = np.asarray(normalized, dtype=np.float32)
    if (
        normalized.shape != (HORIZON, DIMENSION)
        or not np.isfinite(normalized).all()
        or not 1 <= length <= 16
    ):
        raise ValueError(
            "Expected a finite model chunk and an event prefix of one to sixteen"
        )
    result = np.empty((length, 7), np.float32)
    result[:, :6] = np.clip(
        normalized[:length, :6] * MAX_JOINT_INCREMENT,
        -MAX_JOINT_INCREMENT,
        MAX_JOINT_INCREMENT,
    )
    result[:, 6] = np.clip((normalized[:length, 6] + 1) / 2, 0, 1)
    return result
