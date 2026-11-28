"""Single-relocation waypoint distillation. The student has no simulator dependency."""

import re

import cv2
import numpy as np

from evaluation.challengers.constraints.vision import (
    HUES, face, intersect, ray, requested_colour, side_cameras,
)
from evaluation.challengers.vision_ik.kinematics import TABLE_Z, arm, servo, wrist_camera

VIEWS = ("wrist", "left", "right")
PHASES = ("approach", "descend", "close", "lift", "transfer", "lower", "release")
# Each stage predicts XYZ and absolute aperture from one object's image features.
SIDES = ("images",) * 4 + ("goal",) * 3


def landmarks(images, goals, proprio, instruction):
    """Named colour and two-frame change supply object bearings in the reset views."""
    colour = requested_colour(instruction)
    if colour not in HUES:
        return None
    cameras = dict(zip(VIEWS, (wrist_camera(proprio), *side_cameras()), strict=True))
    rays = {"images": {}, "goal": {}}
    for view in VIEWS:
        a, b = [cv2.resize(im[view], (192, 108), interpolation=cv2.INTER_AREA)
                for im in (images, goals)]
        changed = np.max(cv2.absdiff(a, b), axis=2) > 16
        # At a disappearing part, pixels in the other frame may also match its hue
        # (especially a matching bin). Prefer changes unique to the active image.
        for side, img, other in (("images", a, b), ("goal", b, a)):
            hsv = cv2.cvtColor(other, cv2.COLOR_RGB2HSV)
            hue, sat, val = cv2.split(hsv)
            if colour == "white":
                other_matches = (sat < 45) & (val > 160)
            else:
                hue_error = np.abs(hue.astype(int) - HUES[colour])
                other_matches = (np.minimum(hue_error, 180 - hue_error) < 13) & (sat > 70)
            uv = face(img, colour, changed & ~other_matches)
            if uv is None:
                uv = face(img, colour, changed)
            if uv is not None:
                rays[side][view] = ray(uv, cameras[view], img.shape)
    result = {}
    for side, bearings in rays.items():
        if not bearings:
            return None
        top = TABLE_Z + 0.038
        if len(bearings) >= 2:
            projectors = [np.eye(3) - np.outer(d, d) for _, d in bearings.values()]
            point = np.linalg.lstsq(sum(projectors), sum(
                m @ e for m, (e, _) in zip(projectors, bearings.values())), rcond=None)[0]
            top = np.clip(point[2], TABLE_Z + 0.012, TABLE_Z + 0.115)
        if "wrist" in bearings:
            xy = intersect(bearings["wrist"], top)[:2]
        else:
            xy = np.median([intersect(line, top)[:2] for line in bearings.values()], axis=0)
        result[side] = np.r_[xy, top]
    return result


def tokens(instruction):
    return set(re.findall(r"[a-z]+", instruction.lower()))


def features(point, words, vocabulary):
    # Metres in a local tabletop coordinate system. Text effects are regularised
    # more strongly than continuous bearing features in the ridge fit.
    return np.r_[1., (point - [0.6, 0., TABLE_Z]) / 0.10,
                 [0.15 * (w in words) for w in vocabulary]]


class LearnedController:
    period = 4

    def __init__(self, weights):
        with np.load(weights, allow_pickle=False) as model:
            self.coef = model["coef"].copy()
            self.vocabulary = model["vocabulary"].tolist()
            self.dwell = model["dwell"].copy()
        if self.coef.shape != (len(PHASES), 4 + len(self.vocabulary), 4):
            raise ValueError("Invalid waypoint head")
        self.plan = None
        self.index = self.age = 0
        self.status = "reset"

    def act(self, obs):
        state = obs["proprio"]
        if self.status == "reset":
            points = landmarks(obs["images"], obs["goal"], state, obs["instruction"])
            if points is None:
                self.status = "unresolved"
            else:
                words = tokens(obs["instruction"])
                self.plan = np.stack([features(points[s], words, self.vocabulary) @ w
                                      for s, w in zip(SIDES, self.coef, strict=True)])
                self.command = np.asarray(state["joint_pos"]).copy()
                axis = arm(self.command)[1][:, 0]
                self.heading = np.arctan2(axis[1], axis[0])
                self.status = PHASES[0]
        if self.status in {"unresolved", "finished"}:
            return np.tile([0.] * 6 + [1.], (self.period, 1))
        target = self.plan[self.index]
        correction = servo(self.command, target[:3], self.heading)
        increment = correction / max(self.period, np.max(np.abs(correction)) / 0.018)
        self.command += self.period * increment
        self.age += self.period
        # Contact with the supporting surface can stop descent slightly early.
        tolerance = 0.012 if self.status == "lower" else 0.006
        near = np.linalg.norm(state["ee_pos"] - target[:3]) < tolerance
        stationary_fingers = self.status in {"close", "release"}
        if (near or stationary_fingers) and self.age >= self.dwell[self.index]:
            self.index += 1
            self.age = 0
            self.status = PHASES[self.index] if self.index < len(PHASES) else "finished"
        elif self.age >= 160:
            self.status = "unresolved"
        return np.tile(np.r_[increment, np.clip(target[3], 0, 1)], (self.period, 1))
