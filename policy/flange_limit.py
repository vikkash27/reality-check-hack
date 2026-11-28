"""Keep a commanded UR12e step inside the pack's always-on safety box.

The runner still clamps each joint increment to 0.05 rad. It does not scale a
step down to the 0.6 m/s flange stop, and it does not pull J3 back from above
-30 degrees. This applies those limits to the commanded target before the
action is returned.

Joint geometry is the public UR12e chain used by the practice arm model.
"""
from __future__ import annotations

import math

import numpy as np

HOME_Q = np.array(
    [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
    dtype=np.float64,
)
CONTROL_DT = 0.05
STEP_LIMIT = 0.05
FLANGE_SPEED_LIMIT = 0.6
J1_HALF_RANGE = math.pi / 2
J3_LIMITS = (math.radians(-160.0), math.radians(-30.0))
# Joint-origin box in the UR base frame: x, y, and a lower bound on z.
BOX_X = (-0.50, 0.95)
BOX_Y = (-0.60, 0.45)
BOX_Z_MIN = -0.20
LINKS = (
    (0.0, 0.0, 0.1807),
    (0.0, 0.0, 0.0),
    (-0.6127, 0.0, 0.0),
    (-0.57155, 0.0, 0.17415),
    (0.0, -0.11985, 0.0),
    (0.0, 0.11655, 0.0),
)
X_TURNS = (0, 1, 0, 0, 1, -1)


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def arm(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Palm position, joint origins, and the 6x6 geometric Jacobian at ``q``."""
    pos = np.zeros(3)
    rotation = _rz(math.pi)
    origins: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    for offset, turn, joint in zip(LINKS, X_TURNS, q):
        pos = pos + rotation @ np.array(offset)
        rotation = rotation @ _rx(turn * math.pi / 2) @ _rz(float(joint))
        origins.append(pos.copy())
        axes.append(rotation[:, 2].copy())
    pos = pos + rotation[:, 2] * (0.0244 + 0.007 + 0.100)
    origin_m = np.stack(origins)
    axis_m = np.stack(axes)
    jac = np.vstack([np.cross(axis_m, pos - origin_m).T, axis_m.T])
    return pos, origin_m, jac


def _inside_box(origins: np.ndarray) -> bool:
    return bool(
        np.all((origins[:, 0] >= BOX_X[0]) & (origins[:, 0] <= BOX_X[1]))
        and np.all((origins[:, 1] >= BOX_Y[0]) & (origins[:, 1] <= BOX_Y[1]))
        and np.all(origins[:, 2] >= BOX_Z_MIN)
    )


def limit_joint_step(q: np.ndarray, increment: np.ndarray, *, speed_limit: float = FLANGE_SPEED_LIMIT) -> np.ndarray:
    """Return a joint increment that respects the step, joint, speed, and box limits.

    ``q`` is the commanded target before this step, not the measured joint pose.
    The increment's direction is preserved when the flange would be too fast.
    """
    q = np.asarray(q, dtype=np.float64)
    step = np.clip(np.asarray(increment, dtype=np.float64), -STEP_LIMIT, STEP_LIMIT)
    target = q + step
    j1_lo, j1_hi = HOME_Q[0] - J1_HALF_RANGE, HOME_Q[0] + J1_HALF_RANGE
    target[0] = float(np.clip(target[0], j1_lo, j1_hi))
    target[2] = float(np.clip(target[2], J3_LIMITS[0], J3_LIMITS[1]))
    step = target - q
    for _ in range(4):
        _, _, jac = arm(q + step)
        speed = float(np.linalg.norm(jac[:3] @ step) / CONTROL_DT)
        if speed <= speed_limit or speed == 0.0:
            break
        step *= speed_limit / speed
    for _ in range(12):
        _, origins, _ = arm(q + step)
        if _inside_box(origins):
            break
        step *= 0.5
    return step
