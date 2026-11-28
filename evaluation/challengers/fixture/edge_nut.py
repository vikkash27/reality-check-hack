"""Lay an M30 nut that stands on a side flat down onto a face, then hand over to NutSkill.

Two strategies share one protocol: reset(obs, commanded_q, prior=None), act(obs) and the attributes
done, failed, reason, stage, command (the commanded joint target at handover) and nut_xy (the
camera-verified xy of the lying nut). Rows are commanded-target increments, as in NutSkill.

- "nudge": close the fingers, put the pad face behind the nut on its through-hole axis and sweep
  along that axis above the nut's centre. The nut tips over its leading bottom edge (about 29
  degrees) and falls onto a face.
- "regrasp": pinch the two end faces, lift, roll the hand about the grasp point so the axis points
  65 degrees down, lower and release. The nut drops onto a face.

Only public inputs are used: wire images, goal views and proprioception via the shared perception.
A privileged prior can be passed by an evaluator for an upper-bound run; deployed code passes none.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from kinematics import TABLE_Z, arm, rx, rz

LIMITS = np.array([2 * math.pi, 2 * math.pi, math.radians(160), 2 * math.pi, 2 * math.pi, 2 * math.pi])
OPEN_REACH = .1146     # palm to open pad bottom
CLOSED_REACH = .138    # palm to fully closed pad bottom (measured in the public engine)
PAD_HALF = .0075       # closed pads, half thickness along the closing axis
NUT_HALF = .0128       # half thickness along the through-hole axis
NUT_RADIUS = .0266     # hex corner radius
NUT_EDGE_Z = .023      # centre height standing on a flat
PRE_PUSH = .036        # pad centre behind the nut centre at contact height
SWEEP = .052           # pad travel along the axis
PUSH_Z = .030          # pad bottom above the table while sweeping
LAND = .036            # nut centre shift when it falls over its leading edge
BOLT_X = .735          # both bolts (and the decoy) spawn at smaller base x
TILT = math.radians(65)
GRASP_OPEN_Z = .030    # open pad bottom above the table before pinching
GRASP_DEPTH = OPEN_REACH + GRASP_OPEN_Z - NUT_EDGE_Z  # palm to nut centre while pinched
OBSERVE_Z = .285
FIXTURE_HALF = np.array([.125, .115])


def packet(rows):
    return {"type": "action_chunk", "actions": [
        {"type": "joint_delta", "values": dq.tolist(), "gripper": grip} for dq, grip in rows]}


def wrap(angle, reference, period=math.pi):
    """The symmetry-equivalent angle nearest the reference."""
    return reference + (angle - reference + period / 2) % period - period / 2


def fixture_frame(targets):
    """Fixture origin and yaw from fixture_targets; inverts its hole offset."""
    yaw = targets["fixture_yaw"]
    return np.asarray(targets["hole_xy"]) - rz(yaw)[:2, :2] @ [.0072, .0035], yaw


def box_clearance(points, origin, yaw, half=FIXTURE_HALF):
    """Distance of each xy point outside the fixture footprint, negative inside."""
    local = np.abs((np.atleast_2d(points) - origin) @ rz(yaw)[:2, :2]) - half
    outside = np.linalg.norm(np.maximum(local, 0), axis=1)
    return np.where((local <= 0).all(1), local.max(1), outside)


def plan_push(xy, axis_yaw, fixture=None, obstacles=()):
    """Choose the sweep sign along the through-hole axis with the most clearance.

    Returns direction, pad start/end xy, the expected landing xy and the clearance margin.
    The swept path is checked against the fixture footprint, the bolt half-plane x < BOLT_X and
    any extra obstacle points (each kept NUT_RADIUS + 3 cm clear).
    """
    xy = np.asarray(xy, float)
    best = None
    for sign in (1., -1.):
        d = sign * np.array([math.cos(axis_yaw), math.sin(axis_yaw)])
        start, end, land = xy - PRE_PUSH * d, xy + (SWEEP - PRE_PUSH) * d, xy + LAND * d
        path = np.array([start, xy, end, land])
        margins = [float(np.min(path[:, 0] - (BOLT_X - .04)))]
        if fixture is not None:
            margins.append(float(np.min(box_clearance(path, *fixture))) - NUT_RADIUS)
        for p in obstacles:
            margins.append(float(np.min(np.linalg.norm(path - p, axis=1))) - NUT_RADIUS - .03)
        # A small reach preference breaks ties toward the base.
        score = min(margins) - .01 * np.linalg.norm(land)
        if best is None or score > best[0]:
            best = (score, dict(direction=d, start=start, end=end, landing=land, margin=min(margins)))
    return best[1]


def down(heading):
    """Palm frame pointing down; palm x along heading, fingers close along palm y."""
    return rz(heading) @ rx(math.pi)


def servo_pose(q, xyz, rotation):
    pos, actual, jac = arm(q)
    residual = np.r_[xyz - pos, cv2.Rodrigues(rotation @ actual.T)[0][:, 0]]
    return jac.T @ np.linalg.solve(jac @ jac.T + .001 * np.eye(6), residual)


class EdgeNutRecovery:
    def __init__(self, strategy="nudge", max_attempts=2):
        if strategy not in ("nudge", "regrasp"):
            raise ValueError("strategy must be nudge or regrasp")
        self.strategy, self.max_attempts = strategy, max_attempts

    def reset(self, obs, commanded_q, prior=None):
        from .perception import fixture_targets, locate_part
        self.command = np.array(commanded_q, dtype=float, copy=True)
        self.done = self.failed = False
        self.reason = ""
        self.attempt = 0
        self.last_step = self.last_packet = None
        self.log = []
        self.nut_xy = None
        self.start = int(obs["step"])
        palm_x = arm(self.command)[1][:2, 0]
        self.heading = math.atan2(palm_x[1], palm_x[0])
        targets = fixture_targets(obs)
        self.fixture = None if targets is None else fixture_frame(targets)
        bolt = locate_part(obs, "bolt")
        self.obstacles = [] if bolt is None else [np.asarray(bolt["xy"])]
        if prior is None:
            part = locate_part(obs, "nut")
            if part is None:
                return self._fail("nut unobserved")
            prior = part
        self.stage = "observe"
        self.xy, self.yaw = np.asarray(prior["xy"], float), float(prior["yaw"])
        self.pose = prior.get("pose", "on_edge")
        self.verified = prior.get("source") == "wrist"
        self._note(obs, "reset", prior)
        if self.verified:
            self._decide(obs)

    # ------------------------------------------------------------------ bookkeeping

    def _fail(self, reason):
        self.failed, self.reason, self.stage = True, reason, "failed"

    def _enter(self, stage, step):
        self.stage, self.start = stage, step

    def _note(self, obs, event, part):
        self.log.append({"step": int(obs["step"]), "event": event, "stage": getattr(self, "stage", ""),
                         "pose": None if part is None else part.get("pose"),
                         "xy": None if part is None else [round(float(v), 4) for v in part["xy"]],
                         "yaw": None if part is None else round(float(part["yaw"]), 4),
                         "source": None if part is None else part.get("source")})

    def _decide(self, obs):
        """Act on the latest pose: hand over a lying nut, plan another try for a standing one."""
        step = int(obs["step"])
        if self.pose == "lying":
            self.nut_xy = self.xy.copy()
            self.done, self.stage = True, "done"
            return
        if self.attempt >= self.max_attempts:
            return self._fail(f"nut still on edge after {self.attempt} attempts")
        self.attempt += 1
        self.plan = plan_push(self.xy, self.yaw, self.fixture, self.obstacles)
        if self.plan["margin"] < .005:
            return self._fail("no clear direction to lay the nut down")
        d = self.plan["direction"]
        # Fingers close along palm y = (sin h, -cos h); align it with the nut axis.
        self.work_heading = wrap(math.atan2(d[1], d[0]) + math.pi / 2, self.heading)
        palm_y = np.array([math.sin(self.work_heading), -math.cos(self.work_heading)])
        self.roll = TILT if palm_y @ d > 0 else -TILT
        self.grasp_xy = self.xy.copy()
        if self.strategy == "regrasp":
            self.plan["landing"] = self.xy + .015 * d
        self._enter("approach", step)

    # ------------------------------------------------------------------ control

    def _waypoint(self):
        """(xy or palm xyz, palm rotation, grip, heights interpreted as palm z when xyz given)."""
        s, h = self.stage, getattr(self, "work_heading", self.heading)
        if s == "observe":
            return np.r_[self.xy, TABLE_Z + OBSERVE_Z], down(self.heading), 1.
        if s == "verify":
            return np.r_[self.plan["landing"], TABLE_Z + OBSERVE_Z], down(self.heading), 1.
        if self.strategy == "nudge":
            pad = TABLE_Z + CLOSED_REACH
            return {
                "approach": (np.r_[self.plan["start"], pad + .080], down(h), 0.),
                "descend": (np.r_[self.plan["start"], pad + PUSH_Z], down(h), 0.),
                "push": (np.r_[self.plan["end"], pad + PUSH_Z], down(h), 0.),
                "lift": (np.r_[self.plan["end"], pad + .110], down(h), 1.),
            }[s]
        centre = TABLE_Z + NUT_EDGE_Z
        tilted = down(h) @ rx(self.roll)
        held = lambda z, rot: np.r_[self.grasp_xy, centre + z] - rot @ [0, 0, GRASP_DEPTH]
        return {
            "approach": (held(.070, down(h)), down(h), 1.),
            "descend": (held(0., down(h)), down(h), 1.),
            "close": (held(0., down(h)), down(h), 0.),
            "lift": (held(.040, down(h)), down(h), 0.),
            "tilt": (held(.040, tilted), tilted, 0.),
            "lower": (held(.018, tilted), tilted, 0.),
            "release": (held(.018, tilted), tilted, 1.),
            "back": (held(.018, tilted) - tilted @ [0, 0, .06], tilted, 1.),
            "rise": (np.r_[self.grasp_xy, centre + .200], down(h), 1.),
        }[s]

    def _move(self, measured, goal, rotation, grip, max_steps=8, peak_limit=.025):
        planned = arm(self.command)[0]
        bias = np.clip(planned - measured, -.006, .006)
        target = goal + (bias if self.stage in ("descend", "push", "lower") else 0)
        rows = []
        for _ in range(max_steps):
            dq = servo_pose(self.command, target, rotation)
            dq *= min(.22, peak_limit / max(.001, np.max(np.abs(dq))))
            next_q = np.clip(self.command + dq, -LIMITS, LIMITS)
            rows.append((next_q - self.command, grip))
            self.command = next_q
        return packet(rows)

    def act(self, obs):
        step = int(obs["step"])
        if self.last_step == step:
            return self.last_packet
        result = self._advance(obs)
        self.last_step, self.last_packet = step, result
        return result

    def _observe(self, obs, priors):
        from .perception import locate_part
        for prior in priors:
            part = locate_part(obs, "nut", prior=prior)
            if part is not None and part["source"] == "wrist":
                return part
        return None

    def _advance(self, obs):
        if self.failed or self.done:
            return packet([(np.zeros(6), 1.)] * 8)
        step = int(obs["step"])
        ee = np.asarray(obs["proprio"]["ee_pos"], float)
        goal, rotation, grip = self._waypoint()
        held_stage = self.stage in ("close", "release")
        if held_stage:
            response = packet([(np.zeros(6), grip)] * 8)
        else:
            slow = self.stage in ("push", "lower")
            response = self._move(ee, goal, rotation, grip, peak_limit=.012 if slow else .025)
        elapsed = step - self.start
        dist = float(np.linalg.norm(ee - goal))
        nxt = step + len(response["actions"])
        if held_stage:
            if elapsed >= 24:
                self._enter({"close": "lift", "release": "back"}[self.stage], nxt)
            return response
        # Contact stages are judged by elapsed time too: the pad may lag while it tips the nut.
        settled = dist < .004 or (self.stage in ("push", "lower") and dist < .010 and elapsed > 40)
        if not (settled or elapsed > (200 if self.stage == "tilt" else 108)):
            return response
        if dist > .014 and self.stage not in ("push",):
            self._fail(f"{self.stage} waypoint unreachable")
            return response
        if self.stage in ("observe", "verify"):
            priors = [self.xy] if self.stage == "observe" else [self.plan["landing"], self.xy]
            part = self._observe(obs, priors)
            self._note(obs, self.stage, part)
            if part is None:
                self._fail(f"no wrist view of the nut at {self.stage}")
                return response
            self.xy = np.asarray(part["xy"], float)
            if self.stage == "observe" and part["pose"] == "lying" and self.pose == "on_edge":
                # The wrist view can read a standing nut as lying; the side view is the reliable
                # edge test. Keep the side axis and push once: a lying nut passes under the pad.
                self.log[-1]["event"] = "observe_disagrees_keep_side_edge"
            else:
                self.yaw, self.pose = float(part["yaw"]), part["pose"]
            self._decide(obs)
            return response
        if self.stage == "lift" and self.strategy == "regrasp" and obs["proprio"]["gripper"] < .10:
            self._fail("empty pinch after lift")
            return response
        order = {"nudge": ["approach", "descend", "push", "lift", "verify"],
                 "regrasp": ["approach", "descend", "close", "lift", "tilt", "lower", "release",
                             "back", "rise", "verify"]}[self.strategy]
        self._enter(order[order.index(self.stage) + 1], nxt)
        return response


class EdgeAwareNutSkill:
    """NutSkill preceded by the edge recovery when the reset detection reports a standing nut.

    Same reset/act protocol and attributes as NutSkill. NutSkill itself is unchanged. After the
    recovery verifies a lying nut with the wrist camera, a fresh NutSkill is reset from the
    recovery's command and seeded with that wrist estimate (its own side-camera reset estimate can
    lag the moved nut). If the recovery fails, NutSkill starts anyway and may use its own push.
    """

    def __init__(self, strategy="nudge", max_attempts=2, prior_hook=None):
        # strategy None runs NutSkill alone (baseline). prior_hook is evaluator-only (privileged upper bound). Deployed code leaves it None.
        self.strategy, self.max_attempts, self.prior_hook = strategy, max_attempts, prior_hook

    def reset(self, obs, commanded_q):
        from .perception import locate_part
        self.recovery = self.nut = None
        self.handover = []
        part = locate_part(obs, "nut")
        if self.strategy is None or part is None or part["pose"] != "on_edge":
            return self._start_nut(obs, commanded_q)
        self.recovery = EdgeNutRecovery(self.strategy, self.max_attempts)
        prior = None if self.prior_hook is None else self.prior_hook(obs)
        self.recovery.reset(obs, commanded_q, prior=prior)
        self.phase = "recover"
        self.handover.append({"step": int(obs["step"]), "event": "recover",
                              "side_xy": np.round(part["xy"], 4).tolist(), "side_yaw": round(part["yaw"], 4)})

    def _start_nut(self, obs, commanded_q):
        from .nut import NutSkill
        self.phase = "nut"
        self.nut = NutSkill()
        self.nut.reset(obs, commanded_q)
        rec = self.recovery
        if rec is not None and rec.done and not self.nut.failed:
            side = np.asarray(self.nut.xy, float)
            # Interface assumption on NutSkill: xy, side_xy, pose, nut_yaw, edge_yaw attributes.
            self.nut.xy = rec.nut_xy.copy()
            self.nut.side_xy = rec.nut_xy.copy()
            self.nut.pose, self.nut.nut_yaw = "lying", rec.yaw
            if hasattr(self.nut, "edge_yaw"):
                self.nut.edge_yaw = None
            self.handover.append({"step": int(obs["step"]), "event": "nut",
                                  "side_vs_wrist_m": round(float(np.linalg.norm(side - rec.nut_xy)), 4),
                                  "xy": np.round(rec.nut_xy, 4).tolist()})

    @property
    def active(self):
        return self.recovery if self.phase == "recover" else self.nut

    @property
    def done(self):
        return self.phase == "nut" and self.nut.done

    @property
    def failed(self):
        return self.phase == "nut" and self.nut.failed

    @property
    def reason(self):
        return self.active.reason

    @property
    def stage(self):
        return f"edge/{self.recovery.stage}" if self.phase == "recover" else self.nut.stage

    @property
    def command(self):
        return self.active.command

    def act(self, obs):
        if self.phase == "recover" and (self.recovery.done or self.recovery.failed):
            if self.recovery.failed:
                self.handover.append({"step": int(obs["step"]), "event": "recovery_failed",
                                      "reason": self.recovery.reason})
            self._start_nut(obs, self.recovery.command)
        return self.active.act(obs)
