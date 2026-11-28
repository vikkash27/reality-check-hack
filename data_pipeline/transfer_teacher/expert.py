"""Privileged geometric expert. Only the simulator's seven-channel action interface moves the live scene."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from data_pipeline.sim.teacher import BoltToTrayTeacher, Phase, frame_from_x


class PickPlace(BoltToTrayTeacher):
    """Track a grasp, lift and release for one named goal with the native arm IK controller."""

    def __init__(self, world, mj, goal):
        self.world = world
        self.goal = goal
        self.item = world.teacher_scene()["objects"][goal["object"]]
        # The inherited IK solver updates its own scratch MjData.
        env = SimpleNamespace(
            model=world.model,
            data=world.data,
            tip=world.tip,
            target=world.target,
            ctrl_range=world.model.actuator_ctrlrange,
            task=SimpleNamespace(parts=[self.item]),
        )
        super().__init__(env, mj)

    def _plan(self):
        item, goal = self.item, self.goal
        position = np.asarray(item["position"], dtype=float)
        target = np.asarray(goal["target"], dtype=float)
        half = item["half_height"]
        basis = self.env.data.xmat[item["body_id"]].reshape(3, 3)
        yaw = math.atan2(basis[1, 0], basis[0, 0])
        initial = self.site_pose(self.q_target)[1][:2, 0]
        wrist = math.atan2(initial[1], initial[0])
        if item["shape"] in {"puck", "sphere", "peg"}:
            yaw = wrist
        elif item["shape"] == "block":
            yaw += round((wrist - yaw) / (math.pi / 2)) * math.pi / 2
        yaw += round((wrist - yaw) / math.pi) * math.pi
        finish = yaw
        if goal.get("yaw") is not None:
            alignment = goal["yaw"] - math.atan2(basis[1, 0], basis[0, 0])
            finish += (alignment + math.pi / 2) % math.pi - math.pi / 2
        grasp = frame_from_x([math.cos(yaw), math.sin(yaw)])
        place = frame_from_x([math.cos(finish), math.sin(finish)])
        floor = position[2] - half
        grasp_z = max(position[2] + self.pad_offset, floor + self.reach + 0.003)
        # Release above the walls so the fingers can open without pushing the part sideways.
        clearance = (
            0.048
            if self.world.case.family
            in {
                "bin_drop",
                "size_selection",
                "color_sort",
                "ordered_pair",
                "wrong_bin_recovery",
                "occluded_retrieval",
                "sphere_capture",
            }
            else 0.010
        )
        place_z = target[2] + (grasp_z - position[2]) + clearance

        def point(xy, z):
            return np.array([xy[0], xy[1], z])

        return [
            Phase("approach", 1, point(position, grasp_z + 0.115), grasp, 0.012, 18),
            Phase("descend", 1, point(position, grasp_z), grasp, 0.004, 22),
            Phase("close", 0, wait=20),
            Phase("lift", 0, point(position, grasp_z + 0.145), grasp, 0.006, 12),
            Phase("transfer", 0, point(target, place_z + 0.10), place, 0.009, 16),
            Phase("lower", 0, point(target, place_z), place, 0.004, 20),
            Phase("release", 1, wait=16),
            Phase("retreat", 1, point(target, place_z + 0.110), place, 0.008, 12),
            Phase("hold", 1, wait=10000),
        ]

    def _on_phase_end(self):
        pass


class Sequence:
    def __init__(self, world, mj):
        self.world, self.mj = world, mj
        self.goals = world.teacher_scene()["goals"]
        self.index = 0
        self.controller = PickPlace(world, mj, self.goals[0])

    def action(self, step):
        controller = self.controller
        controller.observe(self.world.target)
        if controller.phase.name == "hold" and self.index + 1 < len(self.goals):
            self.index += 1
            controller = self.controller = PickPlace(self.world, self.mj, self.goals[self.index])
        delta, grip, phase = controller.act(step)
        return np.r_[delta, grip], f"{self.goals[self.index]['object']}.{phase}"
