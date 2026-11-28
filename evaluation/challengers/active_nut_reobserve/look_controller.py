"""Add active observation ahead of the existing spatial nut grasp."""
from collections import deque

import numpy as np

from fastener_goals.grounding import Placement
from fastener_goals.policy import FastenerPolicy, GroundedNut
from fixture.nut import equivalent
from fixture.perception import _fixture
from hover import Hover, pause
from kit_choice import NUT_MM, tray_from_registration
from kinematics import TABLE_Z, arm, rz
from look_mode import POSE_LOOK, SOURCE_LOOK
from nut_evidence import agree, comparison_candidates, wrist_evidence
from spatial_tray import placement, request


def viewpoint(xy, offset, heading):
    return np.clip(np.asarray(xy) + offset, [.43, -.57], [.94, -.055]), heading


def pose_viewpoints(xy, heading):
    return (viewpoint(xy, [.016, .012], heading + .14),
            viewpoint(xy, [-.025, .045], heading + .43))


def clear_push(obs, xy, axis, inventory):
    registration = _fixture(obs["goal"]["wrist"])
    if registration is None:
        return False
    origin, yaw = registration
    corridor = xy + np.linspace(-.075, .037, 12)[:, None] * axis
    local = (corridor - origin) @ rz(yaw)[:2, :2]
    # The public fixture half extents are 125 by 115 mm. Use distance
    # to that footprint, with clearance for fingers and seated parts.
    distance = np.linalg.norm(np.maximum(np.abs(local) - [.125, .115], 0.), axis=1)
    if distance.min() < .045:
        return False
    return all(np.linalg.norm(corridor - row.xy, axis=1).min() >= .065 for row in inventory)


def summarize(view):
    if view is None:
        return None
    return dict({key: view[key] for key in ("pose", "size", "rim", "error_px", "margin_px")},
                xy=view["xy"].round(5).tolist(), yaw=view["yaw"])


def apply_verified_pose(skill, evidence):
    skill.xy, skill.nut_yaw = np.asarray(evidence["xy"]), float(evidence["yaw"])
    skill.nut_size = evidence["size"]
    skill.half_height = NUT_MM[skill.nut_size][1] / 2000
    skill.pinch_height = skill.half_height + .0022
    skill.pose, skill.refined, skill.edge_yaw = evidence["pose"], True, None
    if skill.pose == "lying":
        skill.heading = equivalent(skill.nut_yaw + np.pi / 2, skill.heading)
        skill.place_heading = skill.heading + equivalent(skill.pocket_yaw - skill.nut_yaw, 0)


class VerifiedNut(GroundedNut):
    def __init__(self, inventory, source, trace):
        self.inventory = inventory
        self.source = source
        self.trace = trace
        self.look = None
        self.samples = []

    def _advance(self, obs):
        if self.stage == "pose_look":
            return self._verify(obs)
        observing = self.stage == "observe"
        action = super()._advance(obs)
        if observing and (self.stage == "push_approach" or self.reason == "no local wrist refinement"):
            # The returned packet only finishes the observation move. Replace the
            # proposed push before the first closed-gripper packet can be emitted.
            self.failed, self.reason, self.attempt = False, "", 0
            self.stage = "pose_look"
            palm = arm(self.command)[1]
            heading = np.arctan2(palm[1, 0], palm[0, 0])
            self.look_anchor = self.xy.copy()
            self.points = pose_viewpoints(self.look_anchor, heading)
            initial = wrist_evidence(obs, self.look_anchor)
            self.samples.append(initial)
            self.trace["pose"] = {"start": obs["step"], "initial_wrist": summarize(initial), "views": []}
        return action

    def _verify(self, obs):
        step, state = obs["step"], obs["proprio"]
        if self.look is None:
            self.look = Hover(self.command, state, step, self.points)
        action, available = self.look.advance(state, step)
        self.command = self.look.command.copy()
        if self.look.reason:
            self._fail(self.look.reason)
            self.trace["pose"].update(end=step, decision=self.reason)
        if not available:
            return action
        current = wrist_evidence(obs, self.look_anchor)
        matches = [agree(earlier, current) for earlier in self.samples]
        match = next((row for row in matches if row is not None), None)
        self.samples.append(current)
        self.trace["pose"]["views"].append(dict(step=step, evidence=summarize(current),
                                                ee_m=state["ee_pos"]))
        if match is None and self.look.count < len(self.look.viewpoints):
            return action
        if match is None:
            self._fail("wrist viewpoints do not confirm a grasp pose")
            self.trace["pose"].update(end=step, decision=self.reason)
            return action
        apply_verified_pose(self, match)
        if self.pose == "lying":
            self._enter("orient", step + 4)
        else:
            axis = np.array([np.cos(self.nut_yaw), np.sin(self.nut_yaw)])
            if axis[0] < 0:
                axis *= -1
            obstacles = [row for row in self.inventory if row is not self.source]
            directions = [d for d in (axis, -axis) if clear_push(obs, self.xy, d, obstacles)]
            if not directions:
                self._fail("no clearance around the verified edge nut")
                self.trace["pose"].update(end=step, decision=self.reason)
                return action
            self.push = directions[0]
            self.heading = equivalent(self.nut_yaw + np.pi / 2, self.heading, np.pi)
            self.attempt = 2  # Permit the confirmed push once; decline further edge pushes.
            self._enter("push_approach", step + 4)
        self.trace["pose"].update(end=step, decision=self.pose, size=self.nut_size)
        return action


class ObservedFastenerPolicy(FastenerPolicy):
    """Apply active observation only to the spatial nut-to-tray route."""

    def _start(self, obs):
        super()._start(obs)
        self.selection = request(self.instruction)
        self.look_trace = {}
        self.source_look = None
        if not SOURCE_LOOK or self.selection is None or self.constraints or obs["step"]:
            return
        if self.grounding_reason not in ("comparison nut unobserved", "tripod views disagree on the source"):
            return
        movers = [row for row in self.inventory if row.changed >= .55
                  and (row.kind == "nut" or row.error_px >= 2.75)]
        if len(movers) != 1:
            return
        self.anchor = movers[0]
        self.source_samples = []
        self.tray = tray_from_registration(obs["goal"]["wrist"])
        self.source_reason = self.grounding_reason
        palm = arm(self.command)[1]
        heading = np.arctan2(palm[1, 0], palm[0, 0])
        self.comparison = None
        candidates = [row for row in self.inventory
                      if row.changed < .25 and (row.kind == "nut" or row.error_px >= 2.75)
                      and .080 <= np.linalg.norm(row.xy - self.anchor.xy) <= .25]
        points = (
            viewpoint(self.anchor.xy, [-.060, -.028], heading + .14),
            viewpoint(self.anchor.xy, [.030, .065], heading + .43),
        )
        if len(candidates) == 1:
            self.comparison = candidates[0].xy
            mid = (self.anchor.xy + self.comparison) / 2
            points = (viewpoint(mid, [.018, .015], heading + .14),
                      viewpoint(mid, [-.037, .032], heading + .43))
        self.source_look = Hover(self.command, obs["proprio"], obs["step"], points)
        self.look_trace["source"] = {"start": obs["step"], "views": []}

    def _wrist_source(self, obs, trace):
        target = wrist_evidence(obs, self.anchor.xy)
        if self.comparison is None:
            alternatives = comparison_candidates(obs, self.anchor.xy)
        else:
            fit = wrist_evidence(obs, self.comparison)
            alternatives = [fit] if fit is not None else []
        trace.update(wrist_anchor=summarize(target),
                     alternatives=[row["xy"].round(3).tolist() for row in alternatives])
        self.source_samples.append((target, alternatives))
        if len(self.source_samples) < 2 or self.tray is None:
            return []
        (first, a), (second, b) = self.source_samples
        target = agree(first, second)
        matches = [agree(left, right) for left in a for right in b]
        alternatives = [match for match in matches if match is not None]
        if (target is None or target["pose"] != "lying"
                or len(alternatives) != 1 or len(a) != 1 or len(b) != 1):
            return []
        xy, yaw = self.tray
        gap = np.linalg.norm(alternatives[0]["xy"] - xy) - np.linalg.norm(target["xy"] - xy)
        if abs(gap) < .050 or bool(gap > 0) != self.selection:
            return []
        trace["wrist_distance_gap_m"] = float(gap)
        return [Placement("nut", "tray", dict(target, verified_hover=True),
                          self.anchor, xy, yaw, TABLE_Z + .052)]

    def _activate(self, obs):
        spatial = self.selection is not None and self.specialized
        if spatial and self.pending[0].part.get("verified_hover"):
            candidate = self.pending.popleft()
            self.active_name = "nut_to_tray"
            self.active = GroundedNut()
            self.active.reset_constraint(obs, self.command, candidate)
            apply_verified_pose(self.active, candidate.part)
            self.active._enter("orient", obs["step"])
        elif POSE_LOOK and spatial:
            candidate = self.pending.popleft()
            self.active_name = "nut_to_tray"
            self.active = VerifiedNut(self.inventory, candidate.source, self.look_trace)
            self.active.reset_constraint(obs, self.command, candidate)
        else:
            super()._activate(obs)

    def _advance(self, obs):
        if self.source_look is None:
            return super()._advance(obs)
        step = obs["step"]
        self.stage = "source_look"
        action, available = self.source_look.advance(obs["proprio"], step)
        trace = self.look_trace["source"]
        if available:
            constraints, inventory, reason = placement(obs, self.selection)
            same_source = constraints and np.linalg.norm(constraints[0].source.xy - self.anchor.xy) < .028
            view = dict(step=step, matches_anchor=bool(same_source), reason=reason)
            trace["views"].append(view)
            proposals = constraints if same_source else []
            if not proposals and self.source_reason == reason == "comparison nut unobserved":
                proposals = self._wrist_source(obs, view)
            if proposals:
                self.constraints, self.inventory, self.grounding_reason = proposals, inventory, None
                self.specialized = True
                self.pending = deque(proposals)
                trace.update(end=step, decision="confirmed by tripod" if same_source else "confirmed by wrist")
                self.source_look = None
                return action
        if self.source_look.reason or self.source_look.count == len(self.source_look.viewpoints):
            reason = self.source_look.reason or "source unresolved after additional viewpoints"
            trace.update(end=step, decision=reason)
            self.source_look = None
            self.grounding_reason = reason
        return action

    def diagnostics(self):
        return dict(super().diagnostics(), active_look=self.look_trace)
