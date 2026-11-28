"""Experimental acquisition-only filter for a public-observation action proposer.

Requires the pinned grey-kit participant export on PYTHONPATH. All measurements
below come from the wire observation or the controller's own command history.
"""
import re

import cv2
import numpy as np

from challenger import JOINT_LIMITS, chunk
from kinematics import HOME, TABLE_Z, arm, on_plane, right_camera, servo
from vision import blobs, decode, fixture, wrist_target
from washer import ring_from_wrist


def request(text):
    # Only a single unqualified part in a tray. Relative/size requests need
    # explicit grounding across all the other parts first.
    words = re.findall(r"[a-z0-9]+", text.lower())
    match = re.fullmatch(
        r"(?:pick up the (bolt|washer) and (?:place|put) it|"
        r"(?:move|place|drop|carry|set|put) the (bolt|washer)(?: down| over)?) "
        r"(?:to|in|into) the tray", " ".join(words)
    )
    return next((value for value in match.groups() if value), None) if match else None


def sources(current, goal, kind):
    current = current.astype(np.int16)
    delta = (current - goal.astype(np.int16)).mean(axis=2)
    mask = (delta > 25) & (np.ptp(current, axis=2) < 55) & ~fixture(goal)
    results = []
    for group in blobs(mask, 32):
        points = on_plane(group, right_camera(), TABLE_Z + (.014 if kind == "bolt" else .005))
        xy = points[:, :2]
        centre = xy.mean(axis=0)
        if not (.33 < centre[0] < 1.04 and -.65 < centre[1] < .28):
            continue
        length, width = np.sort(np.linalg.eigvalsh(np.cov(xy.T)).clip(0) ** .5 * 3.46)[::-1]
        if kind == "washer" and .025 < width <= length < .095:
            results.append(centre)
        elif kind == "bolt" and .009 < width < .088 and .037 < length < .17:
            results.append(centre)
    return results


def close_aligned(palm_xyz, rotation, xy, height, heading, kind):
    if xy is None:
        return False
    heading_error = (np.arctan2(rotation[1, 0], rotation[0, 0]) - heading + np.pi/2) % np.pi - np.pi/2
    return bool(np.linalg.norm(palm_xyz[:2] - xy) <= .010
                and abs(palm_xyz[2] - (TABLE_Z + height)) <= .009
                and rotation[2, 2] < -.97
                and (kind == "washer" or abs(heading_error) < .25))


class AcquisitionGuard:
    def __init__(self, learner, parameters):
        self.learner = learner
        self.parameters = parameters
        self.episode = None

    def start(self, obs):
        self.episode = obs["episode_id"]
        self.cache = {}
        self.command = HOME.copy()
        self.kind = request(obs["instruction"])
        self.stage = "monitor"
        self.refined = False
        self.reason = None
        self.xy = None
        self.proposed_close = None
        self.heading = np.arctan2(arm(HOME)[1][1, 0], arm(HOME)[1][0, 0])
        self.settled_opening = None
        self.stable_count = 0
        if self.kind is None:
            self.stage, self.reason = "abstain", "unsupported_request"
            return
        matches = sources(decode(obs["images"]["right"]), decode(obs["goal"]["right"]), self.kind)
        if len(matches) != 1:
            self.stage, self.reason = "abstain", "unmatched_source" if not matches else "ambiguous_source"
            return
        self.xy = matches[0]
        self.height = .134 if self.kind == "washer" else self.parameters.heights["descend"]

    def refine(self, obs):
        wrist = decode(obs["images"]["wrist"])
        state = obs["proprio"]
        if self.kind == "bolt":
            detected = wrist_target(wrist, state, self.xy)
            if detected is None:
                return
            centre, angle = detected
            self.heading += (angle - self.heading + np.pi/2) % np.pi - np.pi/2
        else:
            centre = ring_from_wrist(wrist, state, self.xy)
            if centre is None:
                return
        self.xy = centre
        self.refined = True

    def aligned(self, state):
        return self.refined and close_aligned(np.array(state["ee_pos"]), arm(state["joint_pos"])[1],
                                              self.xy, self.height, self.heading, self.kind)

    def motion(self, height, opening):
        # Four 50 ms steps, with smaller moves at the contact plane.
        n = 4
        delta = servo(self.command, np.r_[self.xy, TABLE_Z + height], self.heading)
        cap = .018 if height == self.height else .026
        end = np.clip(self.command + delta / max(1., np.max(np.abs(delta)) / (n * cap)),
                      -JOINT_LIMITS, JOINT_LIMITS)
        return chunk((end - self.command) / n, opening, n)

    def advance(self, obs):
        state = obs["proprio"]
        palm = np.array(state["ee_pos"])
        self.proposed_close = None
        if self.stage == "after_acquisition":
            self.source = "learner"
            return self.learner.act(obs)
        if self.stage == "monitor":
            self.refine(obs)
            wire = self.learner.act(obs)
            actions = wire.get("actions", [wire])
            wants_close = any(a["gripper"] < .5 for a in actions)
            self.proposed_close = wants_close
            if not wants_close:
                self.source = "learner"
                return wire
            # Gate both the measured start and the predicted commanded palm
            # throughout a chunk containing a close.
            q = self.command.copy()
            aligned = self.aligned(state)
            for action in actions:
                q = np.clip(q + np.clip(action["values"], -.05, .05), -JOINT_LIMITS, JOINT_LIMITS)
                if action["gripper"] < .5:
                    pos, rotation, _ = arm(q)
                    aligned &= close_aligned(pos, rotation, self.xy, self.height, self.heading, self.kind)
            if aligned:
                self.stage, self.source = "after_acquisition", "learner"
                return wire
            self.stage = "approach"
        self.source = "geometry"
        if self.stage == "approach":
            self.refine(obs)
            hover = .225
            if np.linalg.norm(palm - np.r_[self.xy, TABLE_Z + hover]) <= .007:
                if self.refined:
                    self.stage = "descend"
                else:
                    self.stage, self.reason = "abstain", "no_wrist_confirmation"
            if self.stage == "approach":
                return self.motion(hover, 1.)
        if self.stage == "descend":
            if self.aligned(state):
                self.stage = "close"
            else:
                return self.motion(self.height, .72 if self.kind == "washer" else 1.)
        if self.stage == "close":
            opening = state["gripper"]
            if self.settled_opening is not None and abs(opening - self.settled_opening) < .012 and opening < .85:
                self.stable_count += 1
            else:
                self.stable_count = 0
            self.settled_opening = opening
            if self.stable_count >= 2:
                if opening <= .12:
                    self.stage, self.reason = "abstain", "empty_jaws"
                else:
                    self.stage = "lift"
            else:
                return self.motion(self.height, 0.)
        if self.stage == "lift":
            if palm[2] >= TABLE_Z + self.height + .06:
                if state["gripper"] > .12:
                    self.stage, self.source = "after_acquisition", "learner"
                    return self.learner.act(obs)
                self.stage, self.reason = "abstain", "opening_collapsed_on_lift"
            else:
                return self.motion(self.height + .085, 0.)
        self.source = "abstain"
        return chunk(np.zeros(6), 1., 12)

    def act(self, obs):
        if self.episode != obs["episode_id"]:
            self.start(obs)
        step = obs["step"]
        if step not in self.cache:
            wire = self.advance(obs)
            for action in wire.get("actions", [wire]):
                self.command = np.clip(self.command + np.clip(action["values"], -.05, .05), -JOINT_LIMITS, JOINT_LIMITS)
            self.cache[step] = wire
        return self.cache[step]
