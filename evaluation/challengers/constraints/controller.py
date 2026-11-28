"""One feedback law for colour-specified relocations. No scene ID or simulator inputs."""

import numpy as np

from evaluation.challengers.vision_ik.kinematics import TABLE_Z, arm, servo

from .vision import keypoints, refine, requested_colour, side_displacement


class ConstraintController:
    """Each call returns four rows of event joint increments and absolute finger opening."""

    period = 4

    def __init__(self):
        self.stage = "localise"
        self.age = 0
        self.source = self.destination = None

    def enter(self, stage):
        self.stage = stage
        self.age = 0

    def act(self, obs):
        state = obs["proprio"]
        palm = np.asarray(state["ee_pos"])
        q = np.asarray(state["joint_pos"])
        if self.stage == "localise":
            self.colour = requested_colour(obs["instruction"])
            pair = keypoints(obs, self.colour) if self.colour else None
            if pair is None:
                self.enter("unresolved")
            else:
                self.source, self.destination = pair
                self.initial_source = self.source.copy()
                self.place_adjustment = np.zeros(2)
                self.command = q.copy()
                axis = arm(q)[1][:, 0]
                self.heading = np.arctan2(axis[1], axis[0])
                self.enter("above_source")

        if self.stage in {"finished", "unresolved"}:
            return np.tile([0.0] * 6 + [1.0], (self.period, 1))

        if self.stage == "above_source" and self.age % 12 == 0:
            refined = refine(obs, self.colour, self.source)
            if refined is not None:
                self.source = 0.8 * self.initial_source + 0.2 * refined

        # Both estimates refer to the same visible top face. Its change in z
        # estimates the difference in support height, including a loose lower piece.
        grip_z = max(TABLE_Z + 0.123, self.source[2] + 0.088)
        place_z = grip_z + self.destination[2] - self.source[2] + 0.021
        clearance_z = max(grip_z, place_z) + 0.102
        stages = {
            "above_source": (self.source, clearance_z, 1.0, "engage"),
            "engage": (self.source, grip_z, 1.0, "close"),
            "close": (self.source, grip_z, 0.0, "raise"),
            "raise": (self.source, clearance_z, 0.0, "carry"),
            "carry": (self.destination, clearance_z, 0.0, "lower"),
            "lower": (self.destination, place_z, 0.0, "align"),
            "align": (self.destination, place_z, 0.0, "open"),
            "open": (self.destination, place_z, 1.0, "retract"),
            "retract": (self.destination, clearance_z, 1.0, "finished"),
        }
        point, height, opening, successor = stages[self.stage]
        target = np.r_[point[:2], height]
        if self.stage in {"align", "open", "retract"}:
            if self.stage == "align" and self.age == 12:
                difference = side_displacement(
                    obs, self.colour, palm - [0, 0, 0.09], self.destination
                )
                if difference is not None and np.linalg.norm(difference[:2]) < 0.045:
                    self.place_adjustment = 0.85 * difference[:2]
            target[:2] += self.place_adjustment
        correction = servo(self.command, target, self.heading)
        # Advance a bounded commanded target; measured position gates each constraint.
        increment = correction / max(self.period, np.max(np.abs(correction)) / 0.018)
        self.command += self.period * increment
        self.age += self.period
        near = np.linalg.norm(palm - target) < 0.006
        if self.stage in {"close", "open"}:
            ready = self.age >= 28
        else:
            ready = near and self.age >= (28 if self.stage == "align" else 12)
        if ready:
            self.enter(successor)
        elif self.age >= 180:
            self.enter("unresolved")
        return np.tile(np.r_[increment, opening], (self.period, 1))
