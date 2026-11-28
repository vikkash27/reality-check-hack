"""Public-wire adapter over the frozen transfer, kit, and guarded-fixture skills."""
from dataclasses import asdict

import numpy as np

from combined.policy import CombinedPolicy
from fastener_goals import grounding
from fixture import perception
from fixture.intent import route_instruction
from fixture.policy import FixturePolicy
from hybrid.planner import plan_instruction
from hybrid.policy import hold
from kit_choice import nut_placement, POCKET_Y
from kinematics import rz
from transfer_dispatch.goals import parse as colour_request
from transfer_dispatch.policy import TransferDispatchPolicy
from tray_choice import placement as tray_placement
from vision import decode

from routing_language import parse


def occupied_seat(obs, step):
    """Verify neutral material at the registered seat in both side-view frames.

    Constrain this skip to known fixed-size seats; a relative identity cannot
    be recovered reliably from an occupied goal region.
    """
    reg = perception._fixture(obs["goal"]["wrist"])
    if reg is None:
        return False
    origin, yaw = reg
    if step.seat == "pocket" and step.selector in ("m24", "m30", "m36"):
        offset = np.array([77.35, POCKET_Y[int(step.selector[1:])]]) / 1000
    elif step.seat == "bore" and step.selector == "m16":
        offset = np.array([.0072, .0035])
    else:
        return False
    camera = perception._side_camera(obs["goal"]["right"], obs["goal"]["wrist"])
    xy = origin + rz(yaw)[:2,:2] @ offset
    uv = perception._project(np.r_[xy, perception.TOP + .009], camera)
    u,v = np.rint(uv).astype(int)
    patches = []
    for field in ("images", "goal"):
        patch = decode(obs[field]["right"])[v-6:v+7, u-6:u+7].astype(float)
        if patch.shape != (13,13,3):
            return False
        material = (np.ptp(patch, axis=2) < 40) & (patch.mean(2) > 105)
        if material.mean() < .55:
            return False
        patches.append(patch)
    return np.abs(patches[0]-patches[1]).mean() < 12


def ground_step(obs, step):
    if step.part == "nut" and step.selector in ("m24","m30","m36","smaller","larger","nearer","farther from"):
        if step.seat == "tray":
            return tray_placement(obs, step.selector)
        return nut_placement(obs, step.selector)
    if step.part == "bolt" and step.seat == "bore" and step.selector in ("m16","smaller"):
        plan = route_instruction(f"Insert the {step.selector} bolt into its matching hole.")
        if plan.ok:
            return grounding.ground(plan, obs)
    return [], [], "unsupported source or destination"


class GroundedDispatch(CombinedPolicy):
    def _start(self, obs):
        FixturePolicy._start(self, obs)
        self.constraints, self.inventory, self.skipped = [], [], []
        self.fixture = self.specialized = True
        self.pending.clear()
        self.requests = parse(self.instruction)
        self.grounding_reason = None
        if obs["step"] != 0 or not self.requests:
            self.grounding_reason = "missing reset" if obs["step"] else "unknown or ambiguous instruction"
            return
        for req in self.requests:
            if occupied_seat(obs, req):
                self.skipped.append(req)
                continue
            if req.preserve:
                self.grounding_reason = "protected seat unconfirmed"
                return
            placements, inventory, reason = ground_step(obs, req)
            self.inventory.extend(inventory)
            if not placements:
                self.grounding_reason = reason
                return
            self.constraints.extend(placements)
        self.pending.extend(self.constraints)

    def _activate(self, obs):
        super()._activate(obs)
        if self.active_name.startswith("bolt_to_") and any(
            req.seat == "pocket" for req in self.skipped
        ):
            self.active.protect_pocket = True

    def diagnostics(self):
        return dict(super().diagnostics(), requested=[asdict(x) for x in self.requests],
                    skipped=[asdict(x) for x in self.skipped], active=self.active_name)


class RoutingPolicy(TransferDispatchPolicy):
    def load(self):
        super().load()
        self.routed = GroundedDispatch()
        self.routed.load()
        self.context = None

    def act(self, obs):
        key = obs["episode_id"]
        text = obs["instruction"]
        goal = tuple(obs["goal"][v] for v in ("left","right","wrist"))
        if self.context is None or self.context[0] != key:
            self.context = (key, text, goal)
            self.invalid = False
            self.opening = float(obs["proprio"]["gripper"])
            self.canonical = None
            self.stock = bool(plan_instruction(text).skills or colour_request(text))
            steps = parse(text)
            if not self.stock and len(steps) == 1:
                s = steps[0]
                if s.seat == "tray" and s.part in ("bolt","washer") and not s.selector and not s.preserve:
                    self.canonical = f"Put the {s.part} in the tray."
        if self.context != (key, text, goal):
            self.invalid = True
        if self.invalid:
            return hold(self.opening)
        if self.stock or self.canonical:
            result = super().act(dict(obs, instruction=self.canonical or text))
        else:
            result = self.routed.act(obs)
        rows = result["actions"] if result["type"] == "action_chunk" else [result]
        self.opening = rows[-1]["gripper"]
        return result

    def diagnostics(self):
        if self.invalid:
            return {"reason":"episode_context_changed", "stage":"hold"}
        if self.stock or self.canonical:
            return dict(super().diagnostics(), dispatch="stock", canonical=self.canonical)
        return dict(self.routed.diagnostics(), dispatch="compositional")
