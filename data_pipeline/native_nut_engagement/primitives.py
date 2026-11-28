"""Native nut placement teacher free of any training or evaluation layout data."""

import math

import numpy as np

from data_pipeline.expanded_native.mixed import PocketTeacher
from data_pipeline.sim.fixture_bolt_teacher import UP
from data_pipeline.sim.nut_teacher import yaw
from data_pipeline.sim.teacher import quat_to_mat


class ClearPocketTeacher(PocketTeacher):
    """Measure the held nut's offset at the pocket and release clear of the rim."""

    def _begin_phase(self, control_step):
        phase = self.phase
        if phase.name == "lower":
            palm = self.env.data.site_xpos[self.env.tip].copy()
            wrist = self.env.data.site_xmat[self.env.tip].reshape(3, 3).copy()
            centre, rotation = self.env.part_pose(self.part.name)
            goal = self.env.task.goals[0]
            target, quaternion = self.env.seated_pose(goal)
            symmetry = math.pi / 3
            angle = (
                yaw(quat_to_mat(quaternion)) - yaw(rotation) + symmetry / 2
            ) % symmetry - symmetry / 2
            c, s = np.cos(angle), np.sin(angle)
            correction = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
            phase.rot = correction @ wrist
            phase.pos = target + 0.028 * UP + correction @ (palm - centre)
            phase.pos[2] = max(
                phase.pos[2], self.env.seats[goal.seat].top_z + self.reach + 0.025
            )
        super()._begin_phase(control_step)
