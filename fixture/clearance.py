"""Isolated post-nut bolt-laydown candidate. All coordinates are public base_link metres."""
import math

import numpy as np

from .bolt import BoltSkill

# The leaning-bolt laydown pitches the approach vector by 0.94 rad. The
# bracket sits 131.4 mm behind the palm and the bolt centre is 109 mm in front.
PITCH = .94
PALM_TO_BRACKET = .1314
BOLT_CENTRE = np.array([-.017, 0., .109])
POCKET_CLEARANCE = .070


def laydown_offset(part, heading, pocket, hole):
    """Move sideways toward the free end of the fixture when the bracket would cross a pocket."""
    axis = np.array([math.cos(heading), math.sin(heading)])
    drop = np.asarray(part) + .105 * axis
    along = float(np.dot(drop - pocket, axis))
    side = np.linalg.norm(drop - pocket - along * axis)
    retreat = ((PALM_TO_BRACKET + BOLT_CENTRE[2]) * math.sin(PITCH)
               + BOLT_CENTRE[0] * math.cos(PITCH))
    # The body swept by pitching spans from behind the palm to the held part.
    if side >= POCKET_CLEARANCE or along <= -POCKET_CLEARANCE:
        return np.zeros(2)
    margin = math.sqrt(max(0., POCKET_CLEARANCE**2 - side**2))
    if along > retreat + margin:
        return np.zeros(2)
    # The observed bore-to-pocket direction chooses the outer table end.
    # A forward slide can run into other fasteners in front of the fixture.
    lateral = np.array([-axis[1], axis[0]])
    if np.dot(lateral, pocket - hole) < 0:
        lateral *= -1
    spacing = np.dot(drop - pocket, lateral)
    return np.clip(POCKET_CLEARANCE - spacing + .010, 0., .125) * lateral


class ClearanceBoltSkill(BoltSkill):
    """Apply only after the router has finished the nut skill, before regrasp."""

    def __init__(self, protect_pocket=True):
        self.protect_pocket = protect_pocket

    def reset(self, obs, commanded_q):
        super().reset(obs, commanded_q)
        self.pocket = None
        self.offset = None

    def observe_seat(self, obs):
        seat = super().observe_seat(obs)
        if seat is not None:
            self.pocket = np.asarray(seat["pocket_xy"])
        return seat

    def act(self, obs):
        stages = ("carry_out", "lay_flat", "drop", "reobserve")
        if self.stage not in stages or not self.protect_pocket or self.pocket is None:
            return super().act(obs)
        if self.offset is None:
            self.offset = laydown_offset(self.target, self.heading, self.pocket, self.hole)
        if not np.any(self.offset):
            return super().act(obs)
        original = self.target
        self.target = original + self.offset
        result = super().act(obs)
        # The frozen controller commits a new wrist-observed pose on reacquisition.
        if not self.regrasped:
            self.target = original
        return result
