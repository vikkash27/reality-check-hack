"""Choose the verified M24 skill only on a corroborated reset observation."""
from collections import deque

from combined.policy import CombinedPolicy
from edge24.edge_grasp import wrist_edge
from edge24.policy import GroundedNut
from edge24.rgb_readout import select
from kit_choice import request
from transfer_dispatch.policy import TransferDispatchPolicy


class DispatchCombined(CombinedPolicy):
    def _start(self, obs):
        super()._start(obs)
        self.edge_route = False
        self.gate = "outside_request"
        if obs["step"] != 0 or request(self.instruction) != "m24":
            return
        placements, inventory, reason = select(obs, "m24", "rgb")
        if reason:
            self.gate = reason
            return
        part = placements[0].part
        if part["pose"] != "on_edge" or part["error_px"] > 5.5 or part["margin_px"] < 1:
            self.gate = "side_posture_unconfirmed"
            return
        if wrist_edge(obs, part["xy"]) is None:
            self.gate = "wrist_posture_unconfirmed"
            return
        self.gate = "confirmed_edge"
        self.edge_route = self.specialized = self.fixture = True
        self.constraints, self.inventory, self.grounding_reason = placements, inventory, None
        self.pending = deque(placements)

    def _activate(self, obs):
        if not self.edge_route:
            return super()._activate(obs)
        placement = self.pending.popleft()
        self.active_name = "nut_to_hex_m24"
        self.active = GroundedNut()
        self.active.reset_constraint(obs, self.command, placement)


class EdgeDispatch(TransferDispatchPolicy):
    def load(self):
        self.original = DispatchCombined()
        self.original.load()
        self.episode = None

    def diagnostics(self):
        return dict(super().diagnostics(), gate=(self.original.gate if self.goal is None
                                                else "outside_request"))
