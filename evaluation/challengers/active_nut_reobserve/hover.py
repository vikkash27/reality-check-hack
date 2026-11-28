"""Bounded, open-gripper wrist reobservation for the participant policy."""
import numpy as np

from fixture.nut import LIMITS, packet
from kinematics import TABLE_Z, arm, servo


HEIGHT = TABLE_Z + .340
TRAVEL_FLOOR = TABLE_Z + .310
MIN_START = TABLE_Z + .258
CHUNK = 4
VIEWS = 2
STEP_LIMIT = 112


def pause():
    return packet([(np.zeros(6), 1.)] * CHUNK)


class Hover:
    """Raise vertically, visit at most two high poses, and never close the gripper."""

    def __init__(self, command, state, step, viewpoints):
        self.command = command.copy()
        ee = np.asarray(state["ee_pos"])
        self.raised = ee[2] >= TRAVEL_FLOOR
        self.lift_xy = ee[:2].copy()
        self.start = int(step)
        self.count = 0
        self.viewpoints = tuple(viewpoints)
        self.reason = None
        if (not 0 < len(self.viewpoints) <= VIEWS
                or any(not (.43 <= xy[0] <= .94 and -.57 <= xy[1] <= -.055)
                       for xy, _ in self.viewpoints)):
            self.reason = "viewpoint outside the observation corridor"

    def advance(self, state, step):
        """Return the next command and whether the latest observation is from a new view."""
        ee = np.asarray(state["ee_pos"])
        if self.reason or self.count >= len(self.viewpoints):
            return pause(), False
        if state["gripper"] < .84 or ee[2] < MIN_START or step - self.start >= STEP_LIMIT:
            self.reason = "observation clearance, gripper state or time limit"
            return pause(), False
        xy, heading = self.viewpoints[self.count]
        if not self.raised:
            if ee[2] >= TRAVEL_FLOOR + .008:
                self.raised = True
            else:
                xy = self.lift_xy
                palm = arm(self.command)[1]
                heading = np.arctan2(palm[1, 0], palm[0, 0])
        if self.raised and ee[2] < TRAVEL_FLOOR:
            self.reason = "measured tool dropped below travel clearance"
            return pause(), False
        target = np.r_[xy, HEIGHT]
        if self.raised and np.linalg.norm(ee - target) < .014:
            self.count += 1
            return pause(), True
        q = self.command.copy()
        rows = []
        for _ in range(CHUNK):
            delta = servo(q, target, heading)
            delta *= min(.20, .018 / max(.001, np.max(np.abs(delta))))
            next_q = np.clip(q + delta, -LIMITS, LIMITS)
            predicted = arm(next_q)[0]
            floor = TRAVEL_FLOOR if self.raised else ee[2] - .010
            if predicted[2] < floor or (not self.raised and np.linalg.norm(predicted[:2] - xy) > .024):
                self.reason = "planned tool left the observation corridor"
                return pause(), False
            rows.append((next_q - q, 1.))
            q = next_q
        self.command = q
        return packet(rows), False
