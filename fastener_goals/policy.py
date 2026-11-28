"""Offline candidate composing image-grounded placements with the existing IK skills."""
import math
from collections import deque

import numpy as np
from fixture.clearance import ClearanceBoltSkill
from fixture.intent import route_instruction
from fixture.nut import FINGER_REACH, NutSkill
from fixture.perception import locate_part
from fixture.guarded import GuardedFixturePolicy
from kinematics import arm

from .grounding import ground


class GroundedNut(NutSkill):
    """Initialize the existing wrist-refined nut grasp with a specified release pose."""

    def reset_constraint(self, obs, command, placement):
        self.command = command.copy()
        self.stage, self.start = 'observe', obs['step']
        self.last_step = self.last_packet = None
        self.done = self.failed = self.refined = False
        self.reason, self.attempt = '', 0
        pose = placement.part
        self.xy = pose['xy'].copy()
        self.nut_yaw, self.pose = pose['yaw'], pose['pose']
        self.side_xy = self.xy.copy()
        self.edge_yaw = self.nut_yaw if self.pose == 'on_edge' else None
        self.push = np.zeros(2)
        self.pocket = placement.target.copy()
        self.top_z, self.pocket_yaw = placement.top, placement.yaw
        self.place_xy = self.pocket.copy()
        palm_x = arm(command)[1][:2, 0]
        self.heading = self.place_heading = math.atan2(palm_x[1], palm_x[0])
        self.held = np.array([0., 0., FINGER_REACH])


class GroundedBolt(ClearanceBoltSkill):
    def reset_constraint(self, obs, command, placement):
        super().reset(obs, command)
        self.placement = placement

    def observe_part(self, obs):
        if self.target is None:
            return self.placement.part
        return locate_part(obs, 'bolt', prior=self.target)

    def observe_seat(self, obs):
        seat = super().observe_seat(obs)
        if seat is not None:
            return dict(seat, hole_xy=self.placement.target, top_z=self.placement.top)
        return None


class FastenerPolicy(GuardedFixturePolicy):
    """Retain the incumbent on recognized routes, specialize its unsupported hold."""

    def _start(self, obs):
        super()._start(obs)
        self.constraints = []
        self.inventory = []
        self.grounding_reason = None
        self.specialized = False
        if self.parse(self.instruction).skills or obs['step'] != 0:
            return
        from kit_choice import request, nut_placement
        selector = request(self.instruction)
        from spatial_tray import request as spatial_request, placement
        nearer = spatial_request(self.instruction)
        if nearer is not None:
            grounded = placement(obs, nearer)
            if not grounded[0]:
                self.fixture = True
                self.pending.clear()
        elif selector:
            grounded = nut_placement(obs, selector)
        else:
            plan = route_instruction(self.instruction)
            if not plan.ok:
                return
            grounded = ground(plan, obs)
        self.constraints, self.inventory, self.grounding_reason = grounded
        if self.constraints:
            self.specialized = self.fixture = True
            self.pending = deque(self.constraints)

    def _activate(self, obs):
        if not self.specialized:
            return super()._activate(obs)
        placement = self.pending.popleft()
        self.active_name = placement.kind + '_to_' + placement.seat
        self.active = (GroundedNut() if placement.kind == 'nut'
                       else GroundedBolt(protect_pocket=any(s['skill'] == 'nut_to_hex_m30'
                                                           for s in self.finished)))
        self.active.reset_constraint(obs, self.command, placement)

    def _advance(self, obs):
        if self.specialized and self.active and self.active.failed:
            self.pending.clear()
        return super()._advance(obs)

    def diagnostics(self):
        diag = super().diagnostics()
        return dict(diag, grounding_reason=self.grounding_reason,
                    inventory=[row.summary() for row in self.inventory],
                    placements=[dict(kind=c.kind, seat=c.seat, source_xy=c.part['xy'].round(5).tolist(),
                                     target_xy=c.target.round(5).tolist(), pose=c.part['pose'],
                                     size=c.source.size) for c in self.constraints])
