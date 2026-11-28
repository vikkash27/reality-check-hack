"""Privileged scripted teacher for bolt_to_tray: pick a lying bolt and place it in the fixture tray.

The teacher reads simulator state (bolt pose, tray pose) and plans gripper-frame waypoints, then tracks
them with damped least-squares IK on a scratch MjData. Each control step it emits one wire action: six
commanded-target increments (rad, clamped to MAX_DELTA) and an absolute gripper opening (1 open, 0 closed).
It is a data generator only; a judged policy never sees the state it reads.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NUM_JOINTS = 6
MAX_DELTA = 0.04  # rad per step; the engine clamps at 0.05
TABLE_Z = 0.0
FINGER_CLEARANCE = 0.014  # fingertips above the table at the grasp
TRAY_CLEARANCE = 0.006  # fingertips above the tray rim at the release
LYING_MAX_AXIS_Z = 0.25  # |bolt axis z| below this counts as lying
ROT_STEP = 0.04  # rad of gripper rotation per step along a move


class UnsupportedScene(ValueError):
    """The seed's start is outside what this teacher handles (e.g. a washer, standing or leaning bolt)."""


# ------------------------------------------------------------------ rotation helpers (numpy only)

def frame_from_x(x_axis: np.ndarray) -> np.ndarray:
    """Gripper frame with +z (approach) straight down and +x along the horizontal `x_axis`."""
    x = np.array([x_axis[0], x_axis[1], 0.0], dtype=float)
    norm = np.linalg.norm(x)
    if norm < 1e-9:
        raise ValueError("x axis has no horizontal component")
    x /= norm
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def rot_error(current: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """Axis-angle-like orientation error (world frame) that drives `current` toward `desired`."""
    return 0.5 * sum(np.cross(current[:, i], desired[:, i]) for i in range(3))


def mat_to_quat(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0."""
    t = np.trace(r)
    if t > 0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0: np.ndarray, q1: np.ndarray, f: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + f * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(min(1.0, dot))
    return (math.sin((1 - f) * theta) * q0 + math.sin(f * theta) * q1) / math.sin(theta)


def rotation_angle(r0: np.ndarray, r1: np.ndarray) -> float:
    c = (np.trace(r0.T @ r1) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


def clip_delta(desired: np.ndarray, target: np.ndarray, limit: float = MAX_DELTA) -> np.ndarray:
    return np.clip(desired - target, -limit, limit)


# ------------------------------------------------------------------ plan

@dataclass
class Phase:
    name: str
    gripper: float
    pos: np.ndarray | None = None  # gripperframe site goal, world; None holds the last setpoint
    rot: np.ndarray | None = None
    speed: float = 0.008  # m per control step along the move
    wait: int = 0  # control steps to hold (wait phases) or extra settle allowance (moves)


@dataclass
class TeacherState:
    phase_index: int = 0
    phase_step: int = 0
    start_pos: np.ndarray | None = None
    start_rot: np.ndarray | None = None
    n_steps: int = 1
    phase_starts: list = field(default_factory=list)  # [(name, first control step)]
    checks: dict = field(default_factory=dict)


class BoltToTrayTeacher:
    """Plan at reset from the live engine env (rc_engine TabletopEnv), then act once per control step."""

    def __init__(self, env, mujoco_module) -> None:
        self.env, self.mj = env, mujoco_module
        m = env.model
        if any(int(m.jnt_qposadr[j]) != j or int(m.jnt_dofadr[j]) != j for j in range(NUM_JOINTS)):
            raise RuntimeError("expected the six arm joints first in qpos and qvel")
        self.scratch = mujoco_module.MjData(m)
        self.lo, self.hi = env.ctrl_range[:NUM_JOINTS, 0].copy(), env.ctrl_range[:NUM_JOINTS, 1].copy()
        self.q_target = np.array(env.target, dtype=float)
        self.part = env.task.parts[0]
        self.pad_offset, self.reach = self._finger_geometry()
        self.state = TeacherState()
        self.phases = self._plan()

    # -------------------------------------------------------------- geometry

    def _finger_geometry(self) -> tuple[float, float]:
        """Pad-centre depth and deepest finger point along the gripper +z (approach), from the open gripper."""
        m, d = self.env.model, self.env.data
        tip = self.env.tip
        r, p = d.site_xmat[tip].reshape(3, 3), d.site_xpos[tip]
        pads, reach = [], 0.0
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            if not body.startswith("gripper/") or not m.geom_contype[g]:
                continue
            centre, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            gr = d.geom_xmat[g].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        corner = d.geom_xpos[g] + gr @ (centre + half * np.array([sx, sy, sz]))
                        reach = max(reach, float((r.T @ (corner - p))[2]))
            if "pad" in m.geom(g).name:
                pads.append(float((r.T @ (d.geom_xpos[g] - p))[2]))
        if not pads:
            raise RuntimeError("no gripper pad geoms found")
        return float(np.mean(pads)), reach

    def site_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, d = self.env.model, self.scratch
        d.qpos[:NUM_JOINTS] = q
        self.mj.mj_kinematics(m, d)
        tip = self.env.tip
        return d.site_xpos[tip].copy(), d.site_xmat[tip].reshape(3, 3).copy()

    def solve_ik(self, q0: np.ndarray, p_des: np.ndarray, r_des: np.ndarray, iters: int = 80) -> np.ndarray:
        m, d, tip = self.env.model, self.scratch, self.env.tip
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            d.qpos[:NUM_JOINTS] = q
            self.mj.mj_kinematics(m, d)
            self.mj.mj_comPos(m, d)
            err = np.concatenate([p_des - d.site_xpos[tip], rot_error(d.site_xmat[tip].reshape(3, 3), r_des)])
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                break
            self.mj.mj_jacSite(m, d, jacp, jacr, tip)
            jac = np.vstack([jacp[:, :NUM_JOINTS], jacr[:, :NUM_JOINTS]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        return q

    # -------------------------------------------------------------- plan

    def _plan(self) -> list[Phase]:
        env, tp = self.env, self.part
        if tp.part.shape != "bolt":
            raise UnsupportedScene(f"teacher handles bolts only, seed has a {tp.part.shape}")
        pts = env.bolt_points(tp.name)
        axis = pts["tip"] - pts["head"]
        if abs(axis[2]) / np.linalg.norm(axis) > LYING_MAX_AXIS_Z:
            raise UnsupportedScene("teacher handles lying bolts only (standing/leaning start)")
        grasp = 0.5 * (pts["under_head"] + pts["tip"])  # middle of the shank
        span_mid = 0.5 * (pts["head"] + pts["tip"])  # the containment points' midpoint
        _p0, r0 = self.site_pose(self.q_target)
        x_grasp = axis[:2] / np.linalg.norm(axis[:2])
        if np.dot(x_grasp, r0[:2, 0]) < 0:
            x_grasp = -x_grasp
        r_grasp = frame_from_x(x_grasp)
        site_grasp_z = max(float(grasp[2]) + self.pad_offset, TABLE_Z + FINGER_CLEARANCE + self.reach)

        tray = env.seats["tray"]
        long_axis = tray.world((0.0, 1.0)) - tray.world((0.0, 0.0))
        x_place = long_axis / np.linalg.norm(long_axis)
        if np.dot(x_place, x_grasp) < 0:
            x_place = -x_place
        r_place = frame_from_x(x_place)
        offset = float(np.dot(span_mid[:2] - grasp[:2], x_grasp))  # span midpoint along the gripper x
        place_xy = np.asarray(tray.xy, dtype=float) - offset * x_place
        site_place_z = tray.top_z + TRAY_CLEARANCE + self.reach
        self.plan_info = {
            "grasp_point": grasp.tolist(), "grasp_x": x_grasp.tolist(), "site_grasp_z": site_grasp_z,
            "place_xy": place_xy.tolist(), "place_x": x_place.tolist(), "site_place_z": site_place_z,
            "pad_offset": self.pad_offset, "finger_reach": self.reach, "span_offset": offset,
            "tray_xy": list(tray.xy), "tray_top_z": tray.top_z, "bolt_start": pts["centre"].tolist(),
        }

        def at(xy, z):
            return np.array([xy[0], xy[1], z], dtype=float)

        return [
            Phase("approach", 1.0, at(grasp, site_grasp_z + 0.12), r_grasp, speed=0.012, wait=20),
            Phase("descend", 1.0, at(grasp, site_grasp_z), r_grasp, speed=0.005, wait=20),
            Phase("close", 0.0, wait=16),
            Phase("lift", 0.0, at(grasp, site_grasp_z + 0.15), r_grasp, speed=0.006, wait=10),
            Phase("transfer", 0.0, at(place_xy, site_place_z + 0.10), r_place, speed=0.010, wait=15),
            Phase("lower", 0.0, at(place_xy, site_place_z), r_place, speed=0.004, wait=15),
            Phase("release", 1.0, wait=12),
            Phase("retreat", 1.0, at(place_xy, site_place_z + 0.12), r_place, speed=0.008, wait=0),
            Phase("hold", 1.0, wait=10**9),
        ]

    # -------------------------------------------------------------- act

    @property
    def phase(self) -> Phase:
        return self.phases[self.state.phase_index]

    def _begin_phase(self, control_step: int) -> None:
        st, ph = self.state, self.phase
        st.phase_step = 0
        st.phase_starts.append((ph.name, control_step))
        if st.start_pos is None:
            st.start_pos, st.start_rot = self.site_pose(self.q_target)
        if ph.pos is not None:
            dist = float(np.linalg.norm(ph.pos - st.start_pos))
            angle = rotation_angle(st.start_rot, ph.rot)
            # Cosine profile: peak speed is pi/2 times the mean, so stretch the step count to match.
            st.n_steps = max(1, math.ceil(1.6 * max(dist / ph.speed, angle / ROT_STEP)))

    def _setpoint(self) -> tuple[np.ndarray, np.ndarray]:
        st, ph = self.state, self.phase
        if ph.pos is None:
            return st.start_pos, st.start_rot
        f = min(1.0, st.phase_step / st.n_steps)
        f = 0.5 - 0.5 * math.cos(math.pi * f)
        pos = st.start_pos + f * (ph.pos - st.start_pos)
        rot = quat_to_mat(slerp(mat_to_quat(st.start_rot), mat_to_quat(ph.rot), f))
        return pos, rot

    def _phase_finished(self, q_des: np.ndarray) -> bool:
        st, ph = self.state, self.phase
        if ph.pos is None:
            return st.phase_step >= ph.wait
        if st.phase_step < st.n_steps or np.abs(q_des - self.q_target).max() > 1e-3:
            return False
        measured = self.env.data.site_xpos[self.env.tip]
        return float(np.linalg.norm(measured - ph.pos)) < 0.004 or st.phase_step >= st.n_steps + ph.wait

    def act(self, control_step: int) -> tuple[np.ndarray, float, str]:
        """The next action (six increments, gripper) and the phase it belongs to."""
        st = self.state
        if not st.phase_starts:
            self._begin_phase(control_step)
        pos, rot = self._setpoint()
        q_des = self.solve_ik(self.q_target, pos, rot)
        if self._phase_finished(q_des) and st.phase_index < len(self.phases) - 1:
            self._on_phase_end()
            st.start_pos, st.start_rot = (self.phase.pos, self.phase.rot) if self.phase.pos is not None \
                else (st.start_pos, st.start_rot)
            st.phase_index += 1
            self._begin_phase(control_step)
            pos, rot = self._setpoint()
            q_des = self.solve_ik(self.q_target, pos, rot)
        st.phase_step += 1
        delta = clip_delta(q_des, self.q_target)
        return delta, self.phase.gripper, self.phase.name

    def observe(self, commanded_target: np.ndarray) -> None:
        """Sync with the engine's commanded target after a step (joint-range clips, speed scaling)."""
        self.q_target = np.array(commanded_target, dtype=float)

    def _on_phase_end(self) -> None:
        name = self.phase.name
        pos, _rot = self.env.part_pose(self.part.name)
        if name == "lift":
            start_z = self.plan_info["bolt_start"][2]
            self.state.checks["lifted_m"] = float(pos[2] - start_z)
        if name == "release":
            self.state.checks["released_in_tray_xy"] = bool(self.env.seats["tray"].in_tray(pos))

    def failure_phase(self, last_phase: str) -> str:
        checks = self.state.checks
        if "lifted_m" in checks and checks["lifted_m"] < 0.05:
            return "grasp"
        if checks.get("released_in_tray_xy") is False:
            return "place"
        return last_phase
