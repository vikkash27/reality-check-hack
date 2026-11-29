"""Scale ACT joint increments before they are returned to the runner.

The runner clamps a joint increment to 0.05 rad and does not apply the 0.6 m/s
flange stop. That stop ends the repetition. This guard tracks the commanded
target, starting at HOME_Q on step 0, and scales each of the six increments so
the predicted flange speed stays at or under 0.50 m/s. It also keeps J1 inside
HOME ± 90 degrees, J3 inside -160 degrees through -30 degrees, and every
guarded joint origin inside the published box. A 1 degree joint margin and a
10 mm box margin keep the command off the stop itself.

The geometry is the public-pack UR12e chain used by the audited VisionIK
controller. It is a command-path estimate. Measured flange speed still has to
be read from the engine.
"""
from __future__ import annotations

import numpy as np

HOME_Q = np.array(
    [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307],
    dtype=np.float64,
)
CONTROL_DT = 0.05
FLANGE_SPEED_LIMIT = 0.50
STEP_LIMIT = 0.05
BOX_MARGIN = 0.010
JOINT_MARGIN = np.deg2rad(1.0)
LINKS = (
    (0.0, 0.0, 0.1807),
    (0.0, 0.0, 0.0),
    (-0.6127, 0.0, 0.0),
    (-0.57155, 0.0, 0.17415),
    (0.0, -0.11985, 0.0),
    (0.0, 0.11655, 0.0),
)
X_TURNS = (0, 1, 0, 0, 1, -1)

JOINT_LOWER = np.full(6, -2.0 * np.pi)
JOINT_UPPER = np.full(6, 2.0 * np.pi)
JOINT_LOWER[0] = HOME_Q[0] - np.pi / 2 + JOINT_MARGIN
JOINT_UPPER[0] = HOME_Q[0] + np.pi / 2 - JOINT_MARGIN
JOINT_LOWER[2] = np.deg2rad(-160.0) + JOINT_MARGIN
JOINT_UPPER[2] = np.deg2rad(-30.0) - JOINT_MARGIN


def _rz(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def flange(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tool0 origin, positional Jacobian, and guarded joint origins."""
    pos = np.zeros(3)
    rotation = _rz(np.pi)
    origins = []
    axes = []
    for offset, turn, joint in zip(LINKS, X_TURNS, q):
        pos = pos + rotation @ np.asarray(offset, dtype=np.float64)
        rotation = rotation @ _rx(turn * np.pi / 2) @ _rz(float(joint))
        origins.append(pos.copy())
        axes.append(rotation[:, 2].copy())
    origin_stack = np.vstack([origins, pos])
    jacobian = np.cross(np.asarray(axes), pos - np.asarray(origins)).T
    return pos, jacobian, origin_stack


def workspace_margin(points: np.ndarray) -> float:
    """Clearance to the nearest published box plane. There is no top plane."""
    return min(
        float(np.min(points[:, 0] + 0.50)),
        float(np.min(0.95 - points[:, 0])),
        float(np.min(points[:, 1] + 0.60)),
        float(np.min(0.45 - points[:, 1])),
        float(np.min(points[:, 2] + 0.20)),
    )


# Near-table descent limit: below SLOW_Z (tool0 height in the base frame, m) the downward flange speed is
# capped at SLOW_VZ m/s. Demos grasp at tool0 z ~0.07-0.11 m and descend at up to 0.3 m/s. None = off.
SLOW_Z = None
SLOW_VZ = 0.12


# Soft barrier (evaluation copy): no hard 0.45 cap / 5 cm keep-out. Flange speed passes unchanged below SOFT_V0 and is
# squashed smoothly (tanh) toward SOFT_VMAX (< 0.6 stop); near a box plane the step is scaled down only when it moves
# toward the plane and the end-point clearance is inside SOFT_M (smooth ramp to 0 at SOFT_HARD).
SOFT = False
SOFT_V0, SOFT_VMAX, SOFT_M, SOFT_HARD = 0.40, 0.57, 0.10, 0.005


def _soft_increment(q: np.ndarray, proposed: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    proposed = np.clip(np.asarray(proposed, dtype=np.float64), -STEP_LIMIT, STEP_LIMIT)
    if not (np.isfinite(q).all() and np.isfinite(proposed).all()) or np.any(q < JOINT_LOWER) or np.any(q > JOINT_UPPER):
        return np.zeros(6)
    scale = 1.0
    for index, value in enumerate(proposed):
        if value > 0:
            scale = min(scale, (JOINT_UPPER[index] - q[index]) / value)
        elif value < 0:
            scale = min(scale, (JOINT_LOWER[index] - q[index]) / value)
    dq = proposed * max(0.0, scale)
    p0, _, o0 = flange(q)
    samples = [flange(q + f * dq) for f in (0.0, 0.5, 1.0)]
    speed = max(float(np.linalg.norm(jac @ dq)) / CONTROL_DT for _, jac, _ in samples)
    speed = max(speed, float(np.linalg.norm(samples[-1][0] - p0)) / CONTROL_DT)
    if speed > SOFT_V0:
        span = SOFT_VMAX - SOFT_V0
        dq = dq * ((SOFT_V0 + span * np.tanh((speed - SOFT_V0) / span)) / speed)
    c0 = workspace_margin(o0)
    c1 = min(workspace_margin(flange(q + dq)[2]), workspace_margin(flange(q + 0.5 * dq)[2]))
    if c1 < c0 and c1 < SOFT_M:
        dq = dq * float(np.clip((c1 - SOFT_HARD) / (SOFT_M - SOFT_HARD), 0.0, 1.0))
    return dq


# Contact guard (Nebius spec, evaluation copy). Active only when TCP height above the table < CG_Z:
#  1) downward TCP speed capped at CG_VZ; 2) a joint increment that moves the commanded target away from the measured
#  pose and would leave it >= CG_LEAD (flange-position distance) is clipped (scaled) so the lead stays < CG_LEAD, or
#  zeroed when no scale works. CG_MEAS is the measured joint vector of the current /act call.
CG = False   # off unless the entrypoint enables it (RC_ACT_CG=1)
CG_Z, CG_VZ, CG_LEAD = 0.10, 0.025, 0.012
CG_TABLE_Z, CG_TCP_DZ = -0.187, -0.132   # table z in base frame; flange->TCP z offset (tool pointing down)
CG_MEAS = None
CG_ALL = False   # apply the lead rule at every height (descent cap stays below CG_Z)
CG_STATS = {"vz_clip": 0, "lead_clip": 0, "lead_zero": 0}


def _contact(q: np.ndarray, dq: np.ndarray) -> np.ndarray:
    if not np.any(dq):
        return dq
    pos, jac, _ = flange(np.asarray(q, dtype=np.float64))
    pos_end = flange(np.asarray(q, dtype=np.float64) + dq)[0]
    height = min(pos[2], pos_end[2]) + CG_TCP_DZ - CG_TABLE_Z
    low = height < CG_Z
    if not low and not CG_ALL:
        return dq
    vz = float((jac @ dq)[2]) / CONTROL_DT
    if low and vz < -CG_VZ:
        dq = dq * (CG_VZ / -vz)
        CG_STATS["vz_clip"] += 1
    if CG_MEAS is not None:
        pm = flange(np.asarray(CG_MEAS, dtype=np.float64))[0]
        d_old = float(np.linalg.norm(pos - pm))
        d_new = float(np.linalg.norm(flange(np.asarray(q, dtype=np.float64) + dq)[0] - pm))
        if d_new >= CG_LEAD and d_new > d_old:
            lo, hi = 0.0, 1.0
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                dm = float(np.linalg.norm(flange(np.asarray(q, dtype=np.float64) + mid * dq)[0] - pm))
                if dm < CG_LEAD or dm <= d_old:
                    lo = mid
                else:
                    hi = mid
            if lo <= 1e-3:
                CG_STATS["lead_zero"] += 1
                return np.zeros(6)
            CG_STATS["lead_clip"] += 1
            dq = dq * lo
    return dq


def safe_increment(q: np.ndarray, proposed: np.ndarray) -> np.ndarray:
    if CG:
        return _contact(q, _safe_increment_inner(q, proposed))
    return _safe_increment_inner(q, proposed)


def _safe_increment_inner(q: np.ndarray, proposed: np.ndarray) -> np.ndarray:
    if SOFT:
        dq = _soft_increment(q, proposed)
        if SLOW_Z is not None and np.any(dq):
            pos, jac, _ = flange(np.asarray(q, dtype=np.float64))
            vz = float((jac @ dq)[2]) / CONTROL_DT
            if pos[2] < SLOW_Z and vz < -SLOW_VZ:
                dq = dq * (SLOW_VZ / -vz)
        return dq
    dq = _safe_increment(q, proposed)
    if SLOW_Z is not None and np.any(dq):
        pos, jac, _ = flange(np.asarray(q, dtype=np.float64))
        vz = float((jac @ dq)[2]) / CONTROL_DT
        if pos[2] < SLOW_Z and vz < -SLOW_VZ:
            dq = dq * (SLOW_VZ / -vz)
    return dq


def _safe_increment(q: np.ndarray, proposed: np.ndarray) -> np.ndarray:
    """Return a scaled joint increment, or zeros when no safe step exists."""
    q = np.asarray(q, dtype=np.float64)
    proposed = np.asarray(proposed, dtype=np.float64)
    if q.shape != (6,) or proposed.shape != (6,):
        return np.zeros(6)
    if not np.isfinite(q).all() or not np.isfinite(proposed).all():
        return np.zeros(6)
    if np.any(q < JOINT_LOWER) or np.any(q > JOINT_UPPER):
        return np.zeros(6)
    proposed = np.clip(proposed, -STEP_LIMIT, STEP_LIMIT)
    scale = 1.0
    for index, value in enumerate(proposed):
        if value > 0:
            scale = min(scale, (JOINT_UPPER[index] - q[index]) / value)
        elif value < 0:
            scale = min(scale, (JOINT_LOWER[index] - q[index]) / value)
    start_pos, _, start_origins = flange(q)
    required_margin = max(0.0, min(BOX_MARGIN, workspace_margin(start_origins)))
    for _ in range(18):
        dq = proposed * max(0.0, scale)
        samples = [flange(q + fraction * dq) for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)]
        clearance = min(workspace_margin(origins) for _, _, origins in samples)
        speed = max(float(np.linalg.norm(jac @ dq)) / CONTROL_DT for _, jac, _ in samples)
        speed = max(speed, float(np.linalg.norm(samples[-1][0] - start_pos)) / CONTROL_DT)
        if clearance >= required_margin - 1e-10 and speed <= FLANGE_SPEED_LIMIT + 1e-10:
            return dq
        scale *= min(0.8, FLANGE_SPEED_LIMIT / speed) if speed > FLANGE_SPEED_LIMIT else 0.5
    return np.zeros(6)


def guard_chunk(rows: np.ndarray, command: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Guard a 1–16 row chunk against the running commanded target.

    Each row is six joint increments plus an absolute gripper. The returned
    command is the target after the last guarded row, so the next chunk can
    continue from it. Step 0 of an episode starts at HOME_Q.
    """
    actions = np.asarray(rows, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 7 or not 1 <= actions.shape[0] <= 16:
        raise ValueError(f"expected 1–16 rows of 7 values, got {actions.shape}")
    target = HOME_Q.copy() if command is None else np.asarray(command, dtype=np.float64).copy()
    guarded = np.empty_like(actions)
    for index, row in enumerate(actions):
        guarded[index, :6] = safe_increment(target, row[:6])
        gripper = row[6]
        guarded[index, 6] = 0.0 if not np.isfinite(gripper) else float(np.clip(gripper, 0.0, 1.0))
        target = target + guarded[index, :6]
    return guarded, target


def _self_check() -> None:
    held, _ = guard_chunk(np.zeros((1, 7)))
    assert np.all(held == 0.0)
    fast = np.zeros((1, 7))
    fast[0, :6] = 0.05
    fast[0, 6] = 2.0
    guarded, command = guard_chunk(fast)
    _, jacobian, origins = flange(command)
    speed = float(np.linalg.norm(jacobian @ guarded[0, :6])) / CONTROL_DT
    assert speed <= FLANGE_SPEED_LIMIT + 1e-8, speed
    assert workspace_margin(origins) >= -1e-8
    assert np.all(np.abs(guarded[0, :6]) <= STEP_LIMIT + 1e-8)
    assert guarded[0, 6] == 1.0
    assert JOINT_LOWER[0] - 1e-8 <= command[0] <= JOINT_UPPER[0] + 1e-8
    assert JOINT_LOWER[2] - 1e-8 <= command[2] <= JOINT_UPPER[2] + 1e-8
    blocked = HOME_Q.copy()
    blocked[0] = JOINT_UPPER[0]
    assert np.all(safe_increment(blocked, np.array([0.05, 0, 0, 0, 0, 0])) == 0.0)
    print(
        "safety_ok"
        f" flange_cap_m_s={FLANGE_SPEED_LIMIT}"
        f" sample_speed_m_s={speed:.3f}"
        f" j1_deg={np.rad2deg(command[0]):.2f}"
        f" j3_deg={np.rad2deg(command[2]):.2f}"
    )


if __name__ == "__main__":
    _self_check()
