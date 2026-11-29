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


def safe(q, previous, *, max_flange_speed=0.35):
    if not np.isfinite(q).all() or np.any(q < LOWER) or np.any(q > UPPER):
        return False
    points = origins(q)
    if np.any(points[:, 0] < -0.49) or np.any(points[:, 0] > 0.94):
        return False
    if np.any(points[:, 1] < -0.59) or np.any(points[:, 1] > 0.44):
        return False
    if np.any(points[:, 2] < -0.19):
        return False
    return np.linalg.norm(points[-1] - origins(previous)[-1]) / 0.05 <= max_flange_speed


def guard(response, initial, *, max_flange_speed=0.35):
    target = np.asarray(initial, dtype=float).copy()
    rows = []
    modified = 0
    source = response["actions"] if response["type"] == "action_chunk" else [response]
    if not 1 <= len(source) <= 16:
        raise ValueError("invalid generated chunk size")
    for action in source:
        requested = np.asarray(action["values"], dtype=float)
        grip = float(action["gripper"])
        if (
            requested.shape != (6,)
            or not np.isfinite(requested).all()
            or not math.isfinite(grip)
        ):
            raise ValueError("invalid generated joint increment")
        delta = np.clip(requested, -0.04, 0.04)
        scale = 1.0
        while scale > 1 / 1024 and not safe(
            target + scale * delta, target, max_flange_speed=max_flange_speed
        ):
            scale *= 0.5
        if not safe(target + scale * delta, target, max_flange_speed=max_flange_speed):
            scale = 0.0
        modified += int(
            scale != 1.0
            or not np.array_equal(delta, requested)
            or not 0.0 <= grip <= 1.0
        )
        applied = scale * delta
        target += applied
        rows.append(
            {
                "type": "joint_delta",
                "values": applied.tolist(),
                "gripper": float(np.clip(grip, 0, 1)),
            }
        )
    return {"type": "action_chunk", "actions": rows}, target, modified


# Public forearm/tool sweep geometry reused from Skills revision 56b3239.
FOREARM_SPINE = np.column_stack(
    (np.linspace(-0.480, -0.080, 33), np.zeros(33), np.full(33, 0.040))
)

FOREARM_SWEEP_MIN = 0.048 + 0.00625 + 0.005

DISTAL_CYLINDERS = np.array([[-0.025, 0.045, 0.025], [0.03135, 0.03751, 0.007]])


def _forearm_margin(start, target, count):
    """Screen the forearm capsule against the distal wrist and gripper base."""
    start = np.asarray(start)
    wrist_angles = start[3:5] + np.linspace(0.0, 1.0, count + 1)[:, None] * (
        target[3:5] - start[3:5]
    )
    first, second = wrist_angles.T
    c1, s1 = np.cos(first), np.sin(first)
    c2, s2 = np.cos(second), np.sin(second)
    # These collision bodies are axisymmetric. Joints before the forearm
    # co-rotate with it, and wrist-3 roll does not move either cylinder.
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
    # The 12.5 mm spine sample interval contributes at most 6.25 mm
    # distance overestimate. Keep 5 mm additional geometry/tracking margin.
    return float(gap.min() - FOREARM_SWEEP_MIN)


def target_in_workspace(point):
    """Test a metric target in the robot base frame against the public cell."""
    from kinematics import TABLE_Z

    try:
        point = np.asarray(point, dtype=float)
    except (ValueError, TypeError):
        return False
    return (
        point.shape == (3,)
        and np.isfinite(point).all()
        and -0.49 <= point[0] <= 0.94
        and -0.59 <= point[1] <= 0.44
        and TABLE_Z - 0.001 <= point[2] <= 1.20
        and np.linalg.norm(point - [0.0, 0.0, 0.1807]) <= 1.35
    )


# Residual travel allowance at the greater of measured and proposed joint rates.
# This is a geometric screen, not an actuator stopping-time guarantee.
CONTROL_DT = 0.05
BRAKING_WINDOW_S = 0.55
CLEARANCE_MARGIN_M = 0.015
MAX_TOOL_CHAIN_M = sum(np.linalg.norm(link) for link in LINKS) + 0.35


# Public embodiment collision primitives, expressed in their actual link frames.
# Each box/cylinder in the distal assembly is enclosed by its listed capsule.
CAPSULE_LINKS = np.array([0, 1, 1, 2, 3, 4, 5, 5, 5])
CAPSULE_START = np.array(
    [
        [0, 0, -0.07],
        [0, 0, 0.01],
        [-0.08, 0, 0.1762],
        [-0.08, 0, 0.04],
        [0, -0.02, 0],
        [0, 0.02, 0],
        [0, 0, -0.05],
        [0, 0, 0],
        [0, 0, 0],
    ]
)
CAPSULE_END = np.array(
    [
        [0, 0, 0.07],
        [0, 0, 0.15],
        [-0.54, 0, 0.1762],
        [-0.48, 0, 0.04],
        [0, -0.10, 0],
        [0, 0.08, 0],
        [0, 0, 0],
        [0, 0, 0.2644],
        rz(7 * np.pi / 8) @ [0, 0.126, 0.032],
    ]
)
CAPSULE_RADII = np.array([0.078, 0.075, 0.065, 0.048, 0.045, 0.042, 0.045, 0.12, 0.075])


def _clear_fast_corridor(
    measured, commanded, target, velocity, transform, surface, obstacles
):
    """Prove clearance for the measured pose, queued target, next row and residual travel."""
    from kinematics import TABLE_Z

    if not isinstance(obstacles, (tuple, list)) or not obstacles:
        return False
    angles = abs(commanded - measured) + abs(target - commanded)
    angles += BRAKING_WINDOW_S * np.maximum(
        abs(velocity), abs(target - commanded) / CONTROL_DT
    )
    if np.any(measured - angles < LOWER) or np.any(measured + angles > UPPER):
        return False
    # A conservative displacement bound for the rotating wrist/gripper cylinders.
    if _forearm_margin(measured, measured, 1) <= CLEARANCE_MARGIN_M + 0.5 * sum(
        angles[3:5]
    ):
        return False

    position, rotation = np.zeros(3), rz(math.pi)
    joints, frames = [], []
    for offset, turn, joint in zip(LINKS, X_TURNS, measured):
        position = position + rotation @ offset
        rotation = rotation @ rx(turn * math.pi / 2) @ rz(joint)
        joints.append(position)
        frames.append(rotation)
    joints, frames = np.array(joints), np.array(frames)
    axes = frames[:, :, 2]
    bodies = frames[CAPSULE_LINKS]
    starts = joints[CAPSULE_LINKS] + np.einsum("nij,nj->ni", bodies, CAPSULE_START)
    spans = np.einsum("nij,nj->ni", bodies, CAPSULE_END - CAPSULE_START)
    radii = CAPSULE_RADII + np.linalg.norm(spans, axis=1) / 32 + CLEARANCE_MARGIN_M
    samples = (
        starts[:, None, :] + np.linspace(0, 1, 17)[None, :, None] * spans[:, None, :]
    )
    # Rotate joints in proximal-to-distal order. Earlier rotations rigidly
    # co-rotate the later axis and the sampled point, preserving their lever arm.
    lever = np.linalg.norm(np.cross(samples[:, :, None, :] - joints, axes), axis=-1)
    lever *= (np.arange(6) <= CAPSULE_LINKS[:, None])[:, None, :]
    travel = lever @ angles
    clearance = radii[:, None] + travel
    x, y, z = samples.transpose(2, 0, 1)
    if np.any(
        np.minimum.reduce([x + 0.49, 0.94 - x, y + 0.59, 0.44 - y, z - TABLE_Z])
        <= clearance
    ):
        return False
    distal = CAPSULE_LINKS == 5
    if np.any(z[distal] - clearance[distal] <= surface[2] + 0.05):
        return False

    # Check separated chain bodies in relative coordinates. Rotations at shared
    # proximal joints cannot create new self-contact between these two bodies.
    for first, link in enumerate(CAPSULE_LINKS):
        for second in np.flatnonzero(CAPSULE_LINKS >= link + 3):
            relative_travel = lever[second, :, link + 1 :] @ angles[link + 1 :]
            dist = np.linalg.norm(
                samples[first, :, None, :] - samples[second, None, :, :], axis=-1
            )
            if np.any(dist <= radii[first] + radii[second] + relative_travel):
                return False

    rotation, translation = transform
    local = (samples - translation) @ rotation
    # Inflating the entire fixture bounding box also protects its internal openings.
    outside = np.maximum(
        np.maximum([-0.125, -0.115, 0.0] - local, local - [0.125, 0.115, 0.115]), 0
    )
    if np.any(np.linalg.norm(outside, axis=-1) <= clearance):
        return False
    for obstacle in obstacles:
        if not isinstance(obstacle, (tuple, list)) or len(obstacle) != 2:
            return False
        center, radius = obstacle
        if (
            not target_in_workspace(center)
            or not isinstance(radius, (int, float, np.floating))
            or not 0 < radius < 1
        ):
            return False
        if np.any(
            np.linalg.norm(samples - np.asarray(center, dtype=float), axis=-1)
            <= clearance + radius
        ):
            return False
    return True


class ObservableMotionGuard:
    """Stock-sensor guards. Tracking error is a proxy, never force/contact."""

    speed_m_s = 0.10
    free_speed_m_s = 0.45
    jump_m = 0.05
    tracking_m = 0.025
    tracking_rad = 0.12

    def __init__(self):
        self.applied_speed_limit = self.speed_m_s
        self.observed_tool_speed = None
        self.last_valid_ee = None
        self.last_targets = {}
        self.last_transform = None
        self.reason = None
        self.tracking_error_m = None
        self.braking = False

    @staticmethod
    def _one(values, grip):
        return {"type": "joint_delta", "values": list(values), "gripper": float(grip)}

    def _brake(self, initial, measured, grip, reason, fatal, transform=None):
        # Zero increments retain the old servo target. Explicitly unwind that
        # target toward measured joints, within the same bounded command guard.
        delta = (
            np.zeros(6)
            if measured is None
            else np.clip(measured - initial, -0.04, 0.04)
        )
        self.applied_speed_limit = self.speed_m_s
        transform = self.last_transform if transform is None else transform
        response, target, modified = self._feedback(self._one(delta, grip), initial)
        # Never emit an unchecked recovery. If the commanded envelope already
        # intersects a surface, allow only a monotonically improving escape.
        prior = self._geometry_depth(initial, transform)
        for fraction in np.linspace(0.0, 1.0, 9):
            depth = self._geometry_depth(
                initial + fraction * (target - initial), transform
            )
            if depth > prior + 1e-7:
                response, target, modified = self._feedback(
                    self._one(np.zeros(6), grip), initial
                )
                reason += ":braking_path_blocked"
                break
            prior = depth
        self.reason, self.braking = reason, bool(np.any(target - initial))
        return response, target, modified + 1, reason, fatal

    @staticmethod
    def _tool(q):
        from kinematics import arm

        palm, rotation, _ = arm(q)
        return np.array(
            [
                palm + rotation @ np.array([0.0, side, reach])
                for reach in (0.0, 0.1146, 0.133)
                for side in (-0.07, 0.0, 0.07)
            ]
        )

    @classmethod
    def _speed_points(cls, q):
        # Stock tool0 is at wrist3. The legacy guard also checks the +24.4 mm proxy.
        return np.vstack((origins(q)[-2:], cls._tool(q)))

    @classmethod
    def _tool_rate(cls, q, velocity):
        from kinematics import arm

        palm, _, jacobian = arm(q)
        linear, angular = jacobian[:3] @ velocity, jacobian[3:] @ velocity
        offsets = cls._speed_points(q) - palm
        return float(np.linalg.norm(linear + np.cross(angular, offsets), axis=1).max())

    @classmethod
    def _fast_row_speed_bound(cls, q, delta):
        # For linear joint interpolation, the norm of each point's second
        # derivative w.r.t. row fraction is bounded by L*(sum abs(delta))^2:
        # differentiate the chain's products of rotations twice. Each instant
        # is at most 1/4 row from one of these two velocity measurements.
        measured = max(
            cls._tool_rate(q + f * delta, delta / CONTROL_DT) for f in (0.25, 0.75)
        )
        curvature = MAX_TOOL_CHAIN_M * np.abs(delta).sum() ** 2 / CONTROL_DT
        return measured + 0.25 * curvature

    def _feedback(self, action, initial, limit=None):
        limit = self.speed_m_s if limit is None else limit
        response, target, modified = guard(action, initial, max_flange_speed=limit)
        delta = target - initial
        # SDK palm/TCP and fingertip speeds include the rotational lever arm.
        start = self._speed_points(initial)
        scale = 1.0
        while (
            np.max(
                np.linalg.norm(
                    self._speed_points(initial + scale * delta) - start, axis=1
                )
            )
            / 0.05
            > limit
        ):
            scale *= 0.5
        if limit == self.free_speed_m_s:
            while self._fast_row_speed_bound(initial, scale * delta) > limit:
                scale *= 0.5
        if scale < 1.0:
            response, target, extra = guard(
                self._one(scale * delta, action["gripper"]),
                initial,
                max_flange_speed=limit,
            )
            modified += extra + 1
        return response, target, modified

    @staticmethod
    def _geometry_depth(q, transform):
        from kinematics import TABLE_Z

        points = origins(q)
        radii = np.array([0.078, 0.075, 0.065, 0.048, 0.045, 0.042, 0.045])
        tool = ObservableMotionGuard._tool(q)
        depth = max(
            0.0,
            -_forearm_margin(q, q, 1),
            float(np.max(TABLE_Z - (points[:, 2] - radii))),
            float(np.max(TABLE_Z - 0.001 - tool[:, 2])),
            float(np.max(-0.49 - tool[:, 0])),
            float(np.max(tool[:, 0] - 0.94)),
            float(np.max(-0.59 - tool[:, 1])),
            float(np.max(tool[:, 1] - 0.44)),
        )
        if transform is not None:
            r, t = transform
            local = (tool - t) @ r
            for lower, upper in [
                ([-0.026, -0.115, 0.0], [0.125, 0.115, 0.115]),
                ([-0.125, -0.115, 0.0], [-0.121, 0.115, 0.022]),
                ([-0.125, -0.115, 0.0], [-0.026, -0.111, 0.022]),
                ([-0.125, 0.111, 0.0], [-0.026, 0.115, 0.022]),
            ]:
                inside = np.minimum(
                    local - np.asarray(lower) - 0.001, np.asarray(upper) - 0.001 - local
                ).min(axis=1)
                depth = max(depth, float(inside.max()))
        return depth

    @staticmethod
    def _geometry_reason(q, transform):
        from kinematics import TABLE_Z, arm

        if _forearm_margin(q, q, 1) <= 0.0:
            return "forearm_tool_self_clearance"
        if not safe(q, q):
            return "commanded_workspace"
        points = origins(q)
        # Public capsule radii, conservatively applied at the link origins.
        radii = np.array([0.078, 0.075, 0.065, 0.048, 0.045, 0.042, 0.045])
        if np.any(points[:, 2] - radii < TABLE_Z):
            return "arm_envelope_table"
        palm, rotation, _ = arm(q)
        # Palm and fingertips are distinct from the flange's safety-box point.
        tool = np.array(
            [
                palm + rotation @ np.array([0.0, side, reach])
                for reach in (0.0, 0.1146, 0.133)
                for side in (-0.07, 0.0, 0.07)
            ]
        )
        if np.any(tool[:, 2] < TABLE_Z - 0.001):
            return "tool_envelope_table"
        if (
            np.any(tool[:, 0] < -0.49)
            or np.any(tool[:, 0] > 0.94)
            or np.any(tool[:, 1] < -0.59)
            or np.any(tool[:, 1] > 0.44)
        ):
            return "tool_workspace"
        if transform is not None:
            r, t = transform
            local = (tool - t) @ r
            # Published fixture-v3 solid block and tray walls (metres).
            boxes = [
                ([-0.026, -0.115, 0.0], [0.125, 0.115, 0.115]),
                ([-0.125, -0.115, 0.0], [-0.121, 0.115, 0.022]),
                ([-0.125, -0.115, 0.0], [-0.026, -0.111, 0.022]),
                ([-0.125, 0.111, 0.0], [-0.026, 0.115, 0.022]),
            ]
            for lower, upper in boxes:
                if np.any(
                    np.all(local > np.asarray(lower) + 0.001, axis=1)
                    & np.all(local < np.asarray(upper) - 0.001, axis=1)
                ):
                    return "tool_fixture_envelope"
        return None

    def apply(
        self,
        response,
        initial,
        obs,
        *,
        grip,
        assignment=None,
        transform=None,
        evidence=None,
        approach_point=None,
        free_space_evidence=None,
        camera_retreat=False,
    ):
        from kinematics import TABLE_Z, arm

        self.applied_speed_limit = self.speed_m_s
        self.observed_tool_speed = None
        self.reason, self.braking = None, False
        initial = np.asarray(initial, dtype=float)
        actions = (
            response["actions"] if response["type"] == "action_chunk" else [response]
        )
        if not 1 <= len(actions) <= 16:
            raise ValueError("invalid generated chunk size")
        # Always consume exactly one element and synchronize both executors to
        # its actual emitted target, including otherwise stationary close/hold.
        first = actions[0]
        requested = np.asarray(first["values"], dtype=float)
        moving = bool(np.any(requested))
        closing = abs(float(first["gripper"]) - grip) > 1e-6
        proprio = obs.get("proprio", {})
        measured = np.asarray(proprio.get("joint_pos", []), dtype=float)
        ee = np.asarray(proprio.get("ee_pos", []), dtype=float)
        if (
            measured.shape != (6,)
            or ee.shape != (3,)
            or not np.isfinite(measured).all()
            or not np.isfinite(ee).all()
        ):
            if moving or closing:
                return self._brake(
                    initial,
                    None,
                    grip,
                    "missing_measured_pose_reobserve",
                    False,
                    transform,
                )
            result = self._feedback(first, initial)
            return (*result, None, False)
        if transform is not None:
            r, t = map(np.asarray, transform)
            if (
                r.shape != (3, 3)
                or t.shape != (3,)
                or not np.isfinite(r).all()
                or not np.isfinite(t).all()
                or np.linalg.norm(r.T @ r - np.eye(3)) > 0.01
                or np.linalg.det(r) < 0.99
            ):
                return self._brake(
                    initial, measured, grip, "invalid_transform_reobserve", False, None
                )
        measured_palm = arm(measured)[0]
        if np.linalg.norm(measured_palm - ee) > 0.020:
            return self._brake(
                initial,
                measured,
                grip,
                "inconsistent_proprio_reobserve",
                True,
                transform,
            )
        if (
            self.last_valid_ee is not None
            and np.linalg.norm(ee - self.last_valid_ee) > self.jump_m
        ):
            return self._brake(
                initial, measured, grip, "measured_pose_jump_reobserve", True, transform
            )
        if not safe(measured, measured, max_flange_speed=self.speed_m_s):
            return self._brake(
                initial, measured, grip, "measured_workspace", True, transform
            )
        velocity = np.asarray(proprio.get("joint_vel", []), dtype=float)
        if velocity.shape != (6,) or not np.isfinite(velocity).all():
            if moving or closing:
                return self._brake(
                    initial,
                    measured,
                    grip,
                    "missing_velocity_reobserve",
                    False,
                    transform,
                )
        else:
            observed_speed = self._tool_rate(measured, velocity)
            self.observed_tool_speed = observed_speed
            if observed_speed > self.free_speed_m_s:
                return self._brake(
                    initial,
                    measured,
                    grip,
                    "measured_tool_speed_proxy",
                    True,
                    transform,
                )
        if _forearm_margin(measured, initial, 8) <= 0.0:
            return self._brake(
                initial,
                measured,
                grip,
                "measured_command_self_clearance",
                True,
                transform,
            )
        self.last_valid_ee = ee.copy()
        self.tracking_error_m = float(np.linalg.norm(arm(initial)[0] - ee))
        if (
            self.tracking_error_m > self.tracking_m
            or np.max(np.abs(initial - measured)) > self.tracking_rad
        ):
            return self._brake(
                initial, measured, grip, "tracking_residual_proxy", True, transform
            )
        if assignment is not None and (moving or closing):
            local = np.asarray(assignment.target_xyz, dtype=float)
            if (
                local.shape != (3,)
                or not np.isfinite(local).all()
                or transform is None
                or not math.isfinite(assignment.confidence)
                or assignment.confidence < 0.5
            ):
                return self._brake(
                    initial,
                    measured,
                    grip,
                    "untrusted_target_reobserve",
                    False,
                    transform,
                )
            r, t = transform
            r, t = np.asarray(r), np.asarray(t)
            if (
                r.shape != (3, 3)
                or t.shape != (3,)
                or not np.isfinite(r).all()
                or not np.isfinite(t).all()
            ):
                return self._brake(
                    initial, measured, grip, "invalid_transform_reobserve", False, None
                )
            world = r @ local + t
            if not target_in_workspace(world):
                return self._brake(
                    initial,
                    measured,
                    grip,
                    "target_workspace_reobserve",
                    False,
                    transform,
                )
            previous = self.last_targets.get(
                (assignment.source_class, assignment.seat_name)
            )
            if previous is not None and np.linalg.norm(world - previous) > self.jump_m:
                return self._brake(
                    initial, measured, grip, "target_jump_reobserve", False, transform
                )
            descending = (
                arm(initial + np.clip(requested, -0.04, 0.04))[0][2]
                < arm(initial)[0][2] - 1e-6
            )
            reason = (
                evidence(assignment, descending)
                if evidence is not None
                else "missing_mask_evidence_reobserve"
            )
            if reason:
                return self._brake(initial, measured, grip, reason, False, transform)
            # Invalid/weak estimates never replace this fixed-fixture baseline.
        if approach_point is not None:
            try:
                approach_point = np.asarray(approach_point, dtype=float)
            except (TypeError, ValueError):
                approach_point = np.array([])
            if approach_point.shape != (3,) or not np.isfinite(approach_point).all():
                return self._brake(
                    initial,
                    measured,
                    grip,
                    "invalid_approach_reobserve",
                    False,
                    transform,
                )
        limit = self.speed_m_s
        if (
            moving
            and not closing
            and assignment is not None
            and transform is not None
            and approach_point is not None
            and free_space_evidence is not None
            and grip >= 0.95
            and 0.95 <= proprio.get("gripper", -1.0) <= 1.0
        ):
            obstacles = free_space_evidence()
            if obstacles is not None:
                fast = self._feedback(first, initial, self.free_speed_m_s)
                if _clear_fast_corridor(
                    measured,
                    initial,
                    fast[1],
                    velocity,
                    transform,
                    approach_point,
                    obstacles,
                ):
                    limit = self.free_speed_m_s
        if self.observed_tool_speed is not None and self.observed_tool_speed > limit:
            return self._brake(
                initial, measured, grip, "measured_tool_speed_proxy", True, transform
            )
        self.applied_speed_limit = limit
        result, target, modified = (
            fast if limit == self.free_speed_m_s else self._feedback(first, initial)
        )
        if camera_retreat and not closing:
            travel = self._tool(target) - self._tool(initial)
            # An unassigned recovery may only lift the entire tool slowly,
            # without lateral travel or a new gripper command near the surface.
            camera_retreat = (
                np.min(travel[:, 2]) > 0
                and np.max(np.linalg.norm(travel[:, :2], axis=1)) <= 0.0005
                and (
                    transform is not None
                    or self._tool(initial)[:, 2].min() > TABLE_Z + 0.135
                )
            )
        if (
            assignment is None
            and (moving or closing)
            and not (camera_retreat and not closing)
        ):
            return self._brake(
                initial, measured, grip, "unassigned_motion_reobserve", False, transform
            )
        if assignment is not None and moving and approach_point is not None:
            before, after = self._tool(initial), self._tool(target)
            vertical = after - before
            descending = bool(np.any(vertical[:, 2] < -1e-6))
            surface = approach_point
            if (
                descending
                and min(before[:, 2].min(), after[:, 2].min()) - surface[2] <= 0.05
            ):
                _, orientation, _ = arm(initial)
                lateral = np.linalg.norm(vertical[:, :2], axis=1).max()
                drop = max(0.0, float(-vertical[:, 2].min()))
                if orientation[2, 2] > -0.95 or lateral > max(0.0005, 0.25 * drop):
                    return self._brake(
                        initial,
                        measured,
                        grip,
                        "nonvertical_final_approach_reobserve",
                        False,
                        transform,
                    )
        # Check the complete emitted joint path, not only the requested waypoint.
        if moving or closing:
            if _forearm_margin(initial, target, 8) <= 0.0:
                return self._brake(
                    initial, measured, grip, "command_self_clearance", True, transform
                )
            for fraction in np.linspace(0.0, 1.0, 9):
                reason = self._geometry_reason(
                    initial + fraction * (target - initial), transform
                )
                if reason:
                    return self._brake(initial, measured, grip, reason, True, transform)
        if assignment is not None and (moving or closing):
            self.last_targets[(assignment.source_class, assignment.seat_name)] = (
                world.copy()
            )
            self.last_transform = (r.copy(), t.copy())
        return result, target, modified + int(len(actions) > 1), None, False
