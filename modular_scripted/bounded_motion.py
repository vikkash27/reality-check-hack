"""Anomaly-only joint-command checking for archived motion chunks.

The commanded tool0 path is bounded kinematically. Measured velocity and target
lag trigger active braking, without claiming a force or physical-speed sensor.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
from kinematics import HOME, LINKS, arm

from .safety import LOWER, UPPER, origins, safe

DT = 0.05
SPEED = 0.45
MAX_INCREMENT = 0.05
LOOKAHEAD = 0.10
SAMPLES = 8
GRASP_DESCENT_SPEED = 0.02
GRASP_DESCENT_MEASURED_SPEED = 0.03
GRASP_DESCENT_LEAD = 0.002

# Exact public forearm/tool clearance construction from safety.py at e1b46be.
FOREARM_SPINE = np.column_stack(
    (np.linspace(-0.480, -0.080, 33), np.zeros(33), np.full(33, 0.040))
)
FOREARM_SWEEP_MIN = 0.048 + 0.00625 + 0.005
DISTAL_CYLINDERS = np.array([[-0.025, 0.045, 0.025], [0.03135, 0.03751, 0.007]])


def _forearm_margin(start, target, count=SAMPLES):
    start = np.asarray(start)
    angles = start[3:5] + np.linspace(0.0, 1.0, count + 1)[:, None] * (
        target[3:5] - start[3:5]
    )
    first, second = angles.T
    c1, s1 = np.cos(first), np.sin(first)
    c2, s2 = np.cos(second), np.sin(second)
    origin = np.array(LINKS[3]) + LINKS[4][1] * np.column_stack(
        (-s1, c1, np.zeros_like(c1))
    )
    axis = np.column_stack((-c1 * s2, -s1 * s2, c2))
    offset, radius, half_length = DISTAL_CYLINDERS.T
    centers = origin[:, None] + (LINKS[5][1] + offset)[None, :, None] * axis[:, None]
    relative = FOREARM_SPINE[None, :, None] - centers[:, None]
    axial = (relative * axis[:, None, None]).sum(axis=-1)
    radial = np.linalg.norm(relative - axial[..., None] * axis[:, None, None], axis=-1)
    gap = np.hypot(
        np.maximum(radial - radius, 0.0), np.maximum(abs(axial) - half_length, 0.0)
    )
    return float(gap.min() - FOREARM_SWEEP_MIN)


def _vector(value, field):
    result = np.asarray(value, dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError(f"{field} requires six finite joint values")
    return result


def _geometry_depth(q):
    points = origins(q)
    return max(
        0.0,
        float(np.max(LOWER - q)) * 0.1,
        float(np.max(q - UPPER)) * 0.1,
        float(-0.49 - points[:, 0].min()),
        float(points[:, 0].max() - 0.94),
        float(-0.59 - points[:, 1].min()),
        float(points[:, 1].max() - 0.44),
        float(-0.19 - points[:, 2].min()),
        -_forearm_margin(q, q, 1),
    )


def _path_reason(start, target):
    if np.max(np.abs(target - start)) > MAX_INCREMENT + 1e-12:
        return "joint_increment"
    fractions = np.linspace(0.0, 1.0, SAMPLES + 1)
    previous = origins(start)[-2:]
    for fraction in fractions[1:]:
        q = start + fraction * (target - start)
        if np.any(q < LOWER) or np.any(q > UPPER):
            return "joint_limit"
        if not safe(q, q, max_flange_speed=SPEED):
            return "workspace"
        point = origins(q)[-2:]
        if (
            np.linalg.norm(point - previous, axis=1).max() / (DT / SAMPLES)
            > SPEED + 1e-9
        ):
            return "commanded_tool0_speed"
        previous = point
    if _forearm_margin(start, target) < 0:
        return "forearm_tool_clearance"
    return None


def _measured_reason(command, measured, velocity):
    # Directional FK differentiation measures the current tool0 velocity proxy.
    epsilon = 1e-5
    measured_speed = np.linalg.norm(
        origins(measured + velocity * epsilon)[-2:]
        - origins(measured - velocity * epsilon)[-2:],
        axis=1,
    ).max() / (2 * epsilon)
    if measured_speed > SPEED + 1e-8:
        return "measured_tool0_speed"
    if _geometry_depth(measured) > 1e-9:
        return "measured_geometry"
    if _geometry_depth(measured + velocity * DT) > 1e-9:
        return "measured_coast_geometry"
    if (
        np.linalg.norm(origins(command)[-2:] - origins(measured)[-2:], axis=1).max()
        / LOOKAHEAD
        > SPEED
    ):
        return "measured_target_lead"
    return None


def _grasp_points(q):
    palm, rotation, _ = arm(q)
    # Published open-gripper envelope. Include palm and both fingertip edges so
    # wrist rotation cannot bypass a vertical-only flange displacement check.
    return np.array(
        [
            palm,
            palm + rotation @ [0.0, -0.07, 0.133],
            palm + rotation @ [0.0, 0.07, 0.133],
        ]
    )


def _descent_path_reason(start, target, measured):
    previous = _grasp_points(start)
    measured_heights = _grasp_points(measured)[:, 2]
    for fraction in np.linspace(0.0, 1.0, SAMPLES + 1)[1:]:
        current = _grasp_points(start + fraction * (target - start))
        if (
            np.max(previous[:, 2] - current[:, 2]) / (DT / SAMPLES)
            > GRASP_DESCENT_SPEED + 1e-9
        ):
            return "grasp_descent_speed"
        if np.max(measured_heights - current[:, 2]) > GRASP_DESCENT_LEAD + 1e-9:
            return "grasp_descent_target_lead"
        previous = current
    return None


def _descent_measured_reason(command, measured, velocity):
    epsilon = 1e-5
    vertical_velocity = (
        _grasp_points(measured + velocity * epsilon)[:, 2]
        - _grasp_points(measured - velocity * epsilon)[:, 2]
    ) / (2 * epsilon)
    if -vertical_velocity.min() > GRASP_DESCENT_MEASURED_SPEED:
        return "grasp_descent_measured_speed"
    if (
        np.max(_grasp_points(measured)[:, 2] - _grasp_points(command)[:, 2])
        > GRASP_DESCENT_LEAD + 1e-9
    ):
        return "grasp_descent_target_lead"
    return None


def _row(delta, grip):
    return {"type": "joint_delta", "values": delta.tolist(), "gripper": float(grip)}


def _response(original, rows):
    if original.get("type") == "joint_delta" and len(rows) == 1:
        return rows[0]
    result = dict(original, type="action_chunk", actions=rows)
    if "chunk_len" in result:
        result["chunk_len"] = len(rows)
    return result


def _active_retreat(command, measured, velocity, grip, reason, *, grasp_descent=False):
    directions = [
        measured - command,
        -velocity * DT,
        measured - velocity * DT - command,
        HOME - command,
    ]
    if grasp_descent:
        jacobian = arm(command)[2]
        upward = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 0.001 * np.eye(6),
            np.array([0.0, 0.0, 0.003, 0.0, 0.0, 0.0]),
        )
        directions.insert(0, upward)
    directions.extend(np.eye(6) * 0.02)
    directions.extend(-np.eye(6) * 0.02)
    initial_depth = _geometry_depth(command)
    initial_lead = np.linalg.norm(
        origins(command)[-2:] - origins(measured)[-2:], axis=1
    ).max()
    choices = []
    for direction in directions:
        if np.linalg.norm(direction) < 1e-8:
            continue
        delta = np.clip(direction, -0.02, 0.02)
        for factor in (1.0, 0.5, 0.25, 0.125):
            applied = delta * factor
            target = command + applied
            if grasp_descent and np.any(
                _grasp_points(target)[:, 2] < _grasp_points(command)[:, 2] - 1e-9
            ):
                continue
            if initial_depth <= 1e-9:
                if _path_reason(command, target) is not None:
                    continue
            else:
                # An already violated envelope needs a monotone escape, not an
                # impossible demand for a safe starting point.
                depths = [
                    _geometry_depth(command + fraction * applied)
                    for fraction in np.linspace(0.0, 1.0, SAMPLES + 1)
                ]
                if (
                    max(depths) > initial_depth + 1e-9
                    or depths[-1] >= initial_depth - 1e-7
                ):
                    continue
                points = [
                    origins(command + fraction * applied)[-2:]
                    for fraction in np.linspace(0.0, 1.0, SAMPLES + 1)
                ]
                if (
                    max(
                        np.linalg.norm(b - a, axis=1).max() for a, b in pairwise(points)
                    )
                    / (DT / SAMPLES)
                    > SPEED
                ):
                    continue
            lead = np.linalg.norm(
                origins(target)[-2:] - origins(measured)[-2:], axis=1
            ).max()
            # Prefer reduction of the known command lead, then deceleration.
            lead_improvement = initial_lead - lead if initial_lead > 1e-5 else 0.0
            score = (
                (initial_depth - _geometry_depth(target)) * 100
                + lead_improvement
                - float(np.dot(applied, velocity)) * 0.05
            )
            choices.append((score, applied, target))
            break
    if not choices:
        raise RuntimeError(f"No bounded active escape for {reason}")
    _, applied, target = max(choices, key=lambda item: item[0])
    return (
        {"type": "action_chunk", "actions": [_row(applied, grip)]},
        target,
        f"active_retreat:{reason}",
    )


def _descent_scale(actions, command, measured):
    """Estimate a conservative scale before exact swept validation."""
    largest = max(np.max(np.abs(action["values"])) for action in actions)
    joint_scale = min(1.0, MAX_INCREMENT / largest) if largest else 1.0
    factor, reason = 1.0, "joint_increment" if joint_scale < 1.0 else None
    initial_points = _grasp_points(command)
    measured_heights = _grasp_points(measured)[:, 2]
    available_lead = np.maximum(
        0.0, GRASP_DESCENT_LEAD - (measured_heights - initial_points[:, 2])
    )
    cursor = command.copy()
    previous_points = initial_points
    previous_flange = origins(command)[-2:]
    for action in actions:
        cursor = cursor + np.asarray(action["values"], dtype=float) * joint_scale
        points = _grasp_points(cursor)
        downward = float(np.max(previous_points[:, 2] - points[:, 2]))
        if downward > GRASP_DESCENT_SPEED * DT:
            factor = min(factor, GRASP_DESCENT_SPEED * DT / downward)
            reason = reason or "grasp_descent_speed"
        cumulative = initial_points[:, 2] - points[:, 2]
        moving_down = cumulative > 1e-12
        if moving_down.any():
            lead_scale = float(
                np.min(available_lead[moving_down] / cumulative[moving_down])
            )
            if lead_scale < 1.0:
                factor = min(factor, lead_scale)
                reason = reason or "grasp_descent_target_lead"
        flange = origins(cursor)[-2:]
        distance = float(np.linalg.norm(flange - previous_flange, axis=1).max())
        if distance > SPEED * DT:
            factor = min(factor, SPEED * DT / distance)
            reason = reason or "commanded_tool0_speed"
        previous_points, previous_flange = points, flange
    scale = joint_scale * factor
    return (scale * 0.95 if scale < 1.0 else 1.0), reason


def _descent_chunk(response, source, command, measured, velocity, grip):
    """Reuse one measured state for at most four fully checked control rows."""
    actions = source[:4]

    def scaled_rows(factor):
        target = command.copy()
        rows = []
        for action in actions:
            delta = np.asarray(action["values"], dtype=float) * factor
            next_target = target + delta
            reason = _path_reason(target, next_target)
            if reason is None:
                reason = _descent_path_reason(target, next_target, measured)
            if reason:
                return None, None, reason
            rows.append(dict(action, values=delta.tolist()))
            target = next_target
        return rows, target, None

    factor, first_reason = _descent_scale(actions, command, measured)
    # One exact verification is enough on the common path. Geometry/curvature
    # can make the endpoint estimate optimistic, so shrink and recheck when
    # necessary. Every emitted row passes the complete original swept checks.
    for _ in range(12):
        if factor <= 0.0:
            break
        rows, target, reason = scaled_rows(factor)
        if reason is None:
            if factor == 1.0:
                if len(actions) == len(source):
                    return response, target, None
                return (
                    _response(response, source[:4]),
                    target,
                    "bounded:grasp_descent_observation_horizon",
                )
            if max(np.linalg.norm(row["values"]) for row in rows) >= 1e-6:
                return (
                    _response(response, rows),
                    target,
                    f"bounded:{first_reason}:chunk",
                )
            break
        first_reason = first_reason or reason
        factor *= 0.5
    return _active_retreat(
        command,
        measured,
        velocity,
        grip,
        first_reason or "grasp_descent_target_lead",
        grasp_descent=True,
    )


def guard_chunk(response, initial_command, obs, grip, *, grasp_descent=False):
    """Return (action, resulting commanded joints, reason), with exact passthrough.

    Archived corrections end at their first changed row. Grasp descent reuses
    the fresh measured state for at most four fully checked, uniformly scaled
    rows, bounding downward fingertip speed and total vertical target lead,
    including a stalled palm. Its default preserves archived motion. Runtime errors identify invalid input or an infeasible
    active escape. The caller must report these instead of inventing a safe pose.
    """
    command = _vector(initial_command, "initial_command").copy()
    proprio = obs.get("proprio", {})
    measured = _vector(proprio.get("joint_pos"), "proprio.joint_pos")
    velocity = _vector(proprio.get("joint_vel"), "proprio.joint_vel")
    grip = float(grip)
    if not math.isfinite(grip) or not 0 <= grip <= 1:
        raise ValueError("grip must be finite and within [0,1]")
    kind = response.get("type")
    if kind == "joint_delta":
        source = [response]
    elif kind == "action_chunk":
        source = response.get("actions", [])
    else:
        raise ValueError("Expected joint_delta or action_chunk")
    if not 1 <= len(source) <= 16 or response.get("chunk_len", len(source)) != len(
        source
    ):
        raise ValueError("Expected 1–16 rows and matching chunk_len")
    for action in source:
        if (
            set(action) != {"type", "values", "gripper"}
            or action.get("type") != "joint_delta"
        ):
            raise ValueError("Expected joint_delta chunk elements")
        _vector(action.get("values"), "action.values")
        opening = float(action.get("gripper"))
        if not math.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError("Action gripper must be finite and within [0,1]")
    reason = _measured_reason(command, measured, velocity)
    if reason is None and grasp_descent:
        reason = _descent_measured_reason(command, measured, velocity)
    if reason:
        return _active_retreat(
            command, measured, velocity, grip, reason, grasp_descent=grasp_descent
        )
    if grasp_descent:
        return _descent_chunk(response, source, command, measured, velocity, grip)
    prefix = []
    for action in source:
        delta = np.asarray(action["values"], dtype=float)
        target = command + delta
        reason = _path_reason(command, target)
        if reason is None and grasp_descent:
            reason = _descent_path_reason(command, target, measured)
        if reason is None:
            prefix.append(action)
            command = target
            continue
        direction = np.clip(delta, -MAX_INCREMENT, MAX_INCREMENT)
        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            applied = direction * factor
            target = command + applied
            if (
                np.linalg.norm(applied) >= 1e-6
                and _path_reason(command, target) is None
                and (
                    not grasp_descent
                    or _descent_path_reason(command, target, measured) is None
                )
            ):
                prefix.append(dict(action, values=applied.tolist()))
                return _response(response, prefix), target, f"bounded:{reason}"
        if prefix:
            return _response(response, prefix), command, f"bounded_prefix:{reason}"
        retreat, target, reason = _active_retreat(
            command, measured, velocity, grip, reason, grasp_descent=grasp_descent
        )
        prefix.extend(retreat["actions"])
        return _response(response, prefix), target, reason
    return response, command, None
