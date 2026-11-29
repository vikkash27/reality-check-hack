"""Simulator-only expert extensions; no state teleporting or engine mutation.

All motion uses the supplied physical step boundary. Unsupported geometries stay
explicit. ExistingTeachers remains available for paired baseline comparisons.
"""

from __future__ import annotations
import math
import numpy as np
from data_pipeline.sim.teacher import (
    BoltToTrayTeacher,
    Phase,
    UnsupportedScene,
    frame_from_x,
)
from data_pipeline.sim.fixture_bolt_teacher import FixtureBoltTeacher
from data_pipeline.sim.nut_teacher import NutToPocketTeacher
from .teacher_adapter import OneGoalEnvironment


class FlatPartPlacementTeacher(BoltToTrayTeacher):
    """Pinch a flat nut/washer, preserve yaw, release over tray or washer bore."""

    def _plan(self):
        env = self.env
        goal = env.task.goals[0]
        part = self.part.part
        position, rotation = env.part_pose(self.part.name)
        if part.shape not in ("nut", "washer") or abs(rotation[2, 2]) < 0.9:
            raise UnsupportedScene("Flat placement requires a flat nut or washer")
        if goal.on or goal.pose or not goal.seat:
            raise UnsupportedScene("Stacking and standing placement are not measured")
        seat = env.seats[goal.seat]
        if seat.kind != "tray" and not (
            seat.kind == "hole_vertical" and part.shape == "washer"
        ):
            raise UnsupportedScene("Expected tray or washer-over-bore goal")
        _, home_rotation = self.site_pose(self.q_target)
        if part.shape == "nut":
            initial = math.atan2(rotation[1, 0], rotation[0, 0]) + math.pi / 2
            home_yaw = math.atan2(home_rotation[1, 0], home_rotation[0, 0])
            angle = initial + math.pi / 3 * round((home_yaw - initial) / (math.pi / 3))
            tangent = np.array([math.cos(angle), math.sin(angle)])
        else:
            tangent = rotation[:2, 0].copy()
            if tangent @ home_rotation[:2, 0] < 0:
                tangent = -tangent
        orientation = frame_from_x(tangent)
        # Pads pinch both outside rims. Keep fingertips 2mm above the surface.
        grasp_z = max(float(position[2]) + self.pad_offset, self.reach + 0.002)
        release_z = seat.top_z + self.reach + 0.040
        target, _ = env.seated_pose(goal)

        def at(xy, z):
            return np.array([xy[0], xy[1], z])

        self.plan_info = {
            "part_start": position.tolist(),
            "target": target.tolist(),
            "grasp_z": grasp_z,
            "release_z": release_z,
        }
        return [
            Phase("approach", 1, at(position, grasp_z + 0.12), orientation, 0.010, 20),
            Phase("descend", 1, at(position, grasp_z), orientation, 0.003, 25),
            Phase("close", 0, wait=24),
            Phase("lift", 0, at(position, grasp_z + 0.15), orientation, 0.005, 20),
            Phase("transfer", 0, at(target, release_z + 0.10), orientation, 0.007, 20),
            Phase("lower", 0, at(target, release_z), orientation, 0.002, 20),
            Phase("release", 1, wait=24),
            Phase("retreat", 1, at(target, release_z + 0.12), orientation, 0.005, 10),
            Phase("hold", 1, wait=10**9),
        ]

    def _begin_phase(self, control_step):
        phase = self.phase
        if phase.name in ("transfer", "lower"):
            position, _ = self.env.part_pose(self.part.name)
            if position[2] < self.plan_info["part_start"][2] + 0.04:
                raise RuntimeError("grasp_lost_before_" + phase.name)
        if phase.name == "lower":
            position, _ = self.env.part_pose(self.part.name)
            palm = self.env.data.site_xpos[self.env.tip]
            target, _ = self.env.seated_pose(self.env.task.goals[0])
            phase.pos[:2] = target[:2] - (position - palm)[:2]
            self.plan_info["slip_compensated_lower_xy"] = phase.pos[:2].tolist()
        super()._begin_phase(control_step)

    def _on_phase_end(self):
        position, _ = self.env.part_pose(self.part.name)
        self.state.checks[self.phase.name] = position.tolist()


class SizedFixtureBoltTeacher(FixtureBoltTeacher):
    """Use actual kit dimensions for each lying bolt rather than M16 constants."""

    def _plan(self):
        pts = self.env.bolt_points(self.part.name)
        if self.part.part.shape != "bolt" or abs(pts["axis"][2]) > 0.25:
            raise UnsupportedScene("Bore insertion requires a lying bolt")
        self.goal = self.env.task.goals[0]
        self.seat = self.env.seats[self.goal.seat]
        if self.seat.kind != "hole_vertical" or self.goal.on:
            raise UnsupportedScene("Only unstacked matching bore insertion is measured")
        grasp = pts["under_head"] + self.fraction * (pts["tip"] - pts["under_head"])
        tangent = pts["axis"][:2].copy()
        if tangent @ self.site_pose(self.q_target)[1][:2, 0] < 0:
            tangent = -tangent
        rotation = frame_from_x(tangent)
        palm = np.array(
            [*grasp[:2], max(float(grasp[2]) + self.pad_offset, self.reach + 0.002)]
        )
        self.plan_info = {
            "initial_axis_headward_world": pts["axis"].tolist(),
            "grasp_world": grasp.tolist(),
            "grasp_fraction": self.fraction,
            "release_height_m": self.release_height,
            "seat_xy": list(self.seat.xy),
            "top_world_z": self.seat.top_z,
            "finger_reach": self.reach,
        }
        up = np.array([0.0, 0.0, 1.0])
        return [
            Phase("approach", 1, palm + 0.15 * up, rotation, 0.009, 20),
            Phase("descend", 1, palm, rotation, 0.003, 24),
            Phase("close", 0, wait=24),
            Phase("lift", 0, palm + 0.27 * up, rotation, 0.004, 20),
            Phase("orient", 0),
            Phase("standoff", 0),
            Phase("align_release", 0),
            Phase("settle", 0, wait=10),
            Phase("release", 1, wait=24),
            Phase("retreat", 1),
            Phase("hold", 1, wait=10**9),
        ]


def expert_for_goal(part, goal):
    if goal.on or goal.pose:
        return None
    if goal.seat == "tray":
        return (
            BoltToTrayTeacher
            if part.shape == "bolt"
            else FlatPartPlacementTeacher
            if part.shape in ("nut", "washer")
            else None
        )
    if goal.seat.startswith("bore_"):
        return (
            SizedFixtureBoltTeacher
            if part.shape == "bolt"
            else FlatPartPlacementTeacher
            if part.shape == "washer"
            else None
        )
    if goal.seat.startswith("hex_") and part.shape == "nut":
        return NutToPocketTeacher
    return None


class SimulatorTruthExpert:
    """Declared-order physical skills with exact target history and explicit limits.

    Success is always decided by the unchanged task engine. Sequential tasks use
    the live pose when starting the next skill. Stop at max_steps in the caller.
    """

    def __init__(self, env, mujoco):
        self.env, self.mj = env, mujoco
        self.index = 0
        self.teacher = None
        self.met_hold = 0
        for goal in env.task.goals:
            part = env.task.part(goal.part).part
            if expert_for_goal(part, goal) is None:
                raise UnsupportedScene(f"Unsupported goal: {part.part_id} -> {goal}")
            _, rotation = env.part_pose(goal.part)
            if part.shape == "bolt" and abs(rotation[2, 0]) > 0.25:
                raise UnsupportedScene("Expert requires a lying bolt")
            if part.shape in ("nut", "washer") and abs(rotation[2, 2]) < 0.9:
                raise UnsupportedScene("Expert requires a flat nut/washer")
        self._start()

    def _start(self):
        goal = self.env.task.goals[self.index]
        cls = expert_for_goal(self.env.task.part(goal.part).part, goal)
        self.teacher = cls(OneGoalEnvironment(self.env, goal), self.mj)
        self.met_hold = 0

    def act(self, step):
        goal = self.env.task.goals[self.index]
        state = next(g for g in self.env.evaluate().goals if g.goal.part == goal.part)
        self.met_hold = self.met_hold + 1 if state.met else 0
        if (
            self.teacher.phase.name == "hold"
            and self.met_hold >= 6
            and self.index + 1 < len(self.env.task.goals)
        ):
            self.index += 1
            self._start()
            goal = self.env.task.goals[self.index]
        self.teacher.observe(self.env.target)
        delta, grip, phase = self.teacher.act(step)
        return np.r_[delta, grip], f"{goal.part}.{phase}"
