"""Camera-only M33 washer-to-tray extension for the pinned VisionIK release."""
import re

import cv2
import numpy as np

from challenger import JOINT_LIMITS, VisionIK, chunk
from kinematics import TABLE_Z, arm, on_plane, right_camera, servo, wrist_camera
from tray import detect_tray
from washer_release_servo import update_release, release_waypoint, release_grip
from vision import blobs, decode, fixture
from washer_rim import side_prior, wrist_refine

WASHER_TOP = TABLE_Z + .005
# Heights from tabletop to palm. At contact the pads extend ~133 mm from the palm.
# The carried ring must pass over the 115 mm fixture block before lowering into the tray.
HEIGHTS = {"approach": .219, "descend": .134, "close": .134, "lift": .32,
           "retry": .225, "transfer": .32, "release": .181, "open": .181, "retreat": .245}
GRIPPER = {"approach": 1., "descend": .72, "retry": 1., "open": 1., "retreat": 1.}


def ring_from_wrist(image, proprio, prior):
    """Find a 60 mm outer rim and its central hole on the observed table plane."""
    camera = wrist_camera(proprio)
    bgr = image.astype(np.int16)
    neutral = np.ptp(bgr, axis=2) < 43
    candidates = []
    for brightness in (100, 132, 160):
        mask = (neutral & (bgr.mean(axis=2) > brightness)).astype(np.uint8)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for i, outer in enumerate(contours):
            hole = hierarchy[0][i][2]
            if hole < 0 or cv2.contourArea(outer) < 45 or cv2.contourArea(contours[hole]) < 12:
                continue
            points = on_plane(outer[:, 0], camera, WASHER_TOP)[:, :2]
            lo, hi = points.min(axis=0), points.max(axis=0)
            span = hi - lo
            if np.any(span < .043) or np.any(span > .078):
                continue
            centre = (lo + hi) / 2
            distance = np.linalg.norm(centre - prior)
            ratio = cv2.contourArea(contours[hole]) / cv2.contourArea(outer)
            if distance < .095 and .12 < ratio < .55:
                error = np.linalg.norm(span - .060) + .25 * distance
                candidates.append((error, centre))
    return min(candidates, key=lambda x: x[0])[1] if candidates else None


def side_washer(current, goal):
    current_i = current.astype(np.int16)
    change = current_i.mean(axis=2) - goal.astype(np.int16).mean(axis=2)
    near = cv2.distanceTransform((~fixture(goal)).astype(np.uint8), cv2.DIST_L2, 3) < 215
    mask = (change > 22) & (np.ptp(current_i, axis=2) < 55) & near & ~fixture(goal)
    candidates = []
    for group in blobs(mask, 28):
        points = on_plane(group, right_camera(), WASHER_TOP)[:, :2]
        span = np.ptp(points, axis=0)
        if np.all((.033 < span) & (span < .09)):
            centre = (points.min(axis=0) + points.max(axis=0)) / 2
            candidates.append((np.linalg.norm(span - .060), centre))
    return min(candidates, key=lambda x: x[0])[1] if candidates else None


def route(instruction):
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    parts = words & {"bolt", "nut", "washer"}
    if "tray" in words and len(parts) == 1 and not words & {"hole", "pocket", "fixture"}:
        return next(iter(parts))
    return "hold"


class WasherTray(VisionIK):
    """Use the original bolt controller unchanged and a separate washer state machine."""

    def advance(self, obs):
        job = route(obs["instruction"])
        if job == "bolt":
            return super().advance(obs)
        if job != "washer":
            return chunk(np.zeros(6), 1., 16)
        return self.washer_step(obs)

    def washer_step(self, obs):
        pose = obs["proprio"]
        t = obs["step"]
        if self.stage == "detect":
            right, goal = decode(obs["images"]["right"]), decode(obs["goal"]["right"])
            self.target, self.use_chromatic_rim = side_prior(right, goal, side_washer)
            destination = detect_tray(right, goal, goal_wrist=decode(obs["goal"]["wrist"]),
                                      goal_arm_q=self.parameters.goal_arm_q)
            if self.target is None or destination is None:
                self.stage = "missing"
            else:
                self.tray, self.heading = destination
                # The ring is rotationally symmetric. Use the nearer equivalent wrist orientation.
                palm = arm(self.command)[1][:, 0]
                initial = np.arctan2(palm[1], palm[0])
                self.heading = initial + (self.heading - initial + np.pi / 2) % np.pi - np.pi / 2
                self.refined = False
                self.stage = "approach"
        if self.stage in ("finished", "missing"):
            return chunk(np.zeros(6), 1., 16)
        if self.stage in ("approach", "descend"):
            detection = wrist_refine(decode(obs["images"]["wrist"]), pose, self.target, self.use_chromatic_rim, ring_from_wrist)
            if detection is not None:
                self.target = detection
                self.refined = True

        placing = self.stage in ("transfer","release","open","retreat")
        xy = self.tray if placing else self.target
        update_release(self, obs, pose)
        xy, height = release_waypoint(self, xy, HEIGHTS[self.stage])
        goal = np.r_[xy, TABLE_Z + height]
        grip = release_grip(self,pose,GRIPPER.get(self.stage, 0.))
        n = int(self.parameters.control["chunk_steps"])
        delta = servo(self.command, goal, self.heading)
        cap = .018 if self.stage in ("descend", "close", "release", "open") else .028
        increment = delta / max(n, np.max(np.abs(delta)) / cap)
        next_command = np.clip(self.command + n * increment, -JOINT_LIMITS, JOINT_LIMITS)
        inc = (next_command - self.command) / n
        self.command = next_command
        near = np.linalg.norm(np.array(pose["ee_pos"]) - goal) < .004
        age = t - self.stage_step
        stage = self.stage
        if stage == "approach" and near:
            self.stage = "descend" if self.refined else "missing"
        elif stage == "descend" and near:
            self.stage = "close"
        elif stage == "close" and age >= 30:
            self.stage = "lift"
        elif stage == "lift" and near:
            self.stage = "transfer" if pose["gripper"] > .19 else "retry"
        elif stage == "retry" and near:
            self.retries += 1
            self.refined = False
            self.stage = "approach" if self.retries <= 2 else "missing"
        elif stage == "transfer" and near:
            self.stage = "release"
        elif stage == "release" and near:
            self.stage = "open"
        elif stage == "open" and age >= 24:
            self.stage = "retreat"
        elif stage == "retreat" and near:
            self.stage = "finished"
        elif age >= 120:
            self.stage = "missing" if stage == "retry" or placing else "retry"
        if stage != self.stage:
            self.stage_step = t
        return chunk(inc, grip, n)
