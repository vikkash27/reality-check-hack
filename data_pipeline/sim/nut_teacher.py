"""Generate training demonstrations for flat M30 nuts using simulator-only poses."""
import math

import numpy as np

from .teacher import BoltToTrayTeacher, Phase, UnsupportedScene, frame_from_x, quat_to_mat


def yaw(rotation):
    return math.atan2(rotation[1, 0], rotation[0, 0])


class NutToPocketTeacher(BoltToTrayTeacher):
    """Reuse the arm trajectory tracker to pinch opposite flats and align the nut to its pocket."""

    def _plan(self):
        position, rotation = self.env.part_pose(self.part.name)
        if self.part.part.shape != "nut" or abs(rotation[2, 2]) < 0.9:
            raise UnsupportedScene("This teacher needs a nut lying flat on the table")
        goal = self.env.task.goals[0]
        target, quaternion = self.env.seated_pose(goal)
        seat = self.env.seats[goal.seat]
        if seat.kind != "hex_pocket":
            raise UnsupportedScene("Expected a matching hex pocket")
        symmetry = math.pi / 3
        initial = yaw(rotation)
        wrist = yaw(self.site_pose(self.q_target)[1])
        # The finger closing axis is perpendicular to the gripper frame's x axis.
        tangent = initial + math.pi / 2
        grasp = tangent + symmetry * round((wrist - tangent) / symmetry)
        alignment = (yaw(quat_to_mat(quaternion)) - initial + symmetry / 2) % symmetry - symmetry / 2
        grasp_rot = frame_from_x([math.cos(grasp), math.sin(grasp)])
        place_rot = frame_from_x([math.cos(grasp + alignment), math.sin(grasp + alignment)])
        grasp_z = self.reach + 0.006
        release_z = seat.top_z + self.reach + 0.002

        def point(xy, z):
            return np.array([xy[0], xy[1], z])

        self.plan_info = {"nut_start": position.tolist(), "target": target.tolist(),
                          "grasp_yaw": grasp, "rotation_to_seat_rad": alignment}
        return [
            Phase("approach", 1, point(position, grasp_z + .12), grasp_rot, .012, 20),
            Phase("descend", 1, point(position, grasp_z), grasp_rot, .004, 25),
            Phase("close", 0, wait=20),
            Phase("lift", 0, point(position, grasp_z + .14), grasp_rot, .005, 12),
            Phase("transfer", 0, point(target, release_z + .10), place_rot, .007, 20),
            Phase("lower", 0, point(target, release_z), place_rot, .003, 20),
            Phase("release", 1, wait=18),
            Phase("retreat", 1, point(target, release_z + .11), place_rot, .008, 15),
            Phase("hold", 1, wait=10**9),
        ]

    def _on_phase_end(self):
        position, _ = self.env.part_pose(self.part.name)
        self.state.checks[self.phase.name] = position.tolist()

    def failure_phase(self, last_phase):
        return last_phase
