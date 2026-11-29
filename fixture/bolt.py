"""Grasp the smaller M16 by its head and rotate its tip into the perceived bore."""
import math

import cv2
import numpy as np

from challenger import JOINT_LIMITS, chunk
from kinematics import TABLE_Z, arm, rx, rz


def pitched(heading, angle):
    c, s = math.cos(angle), math.sin(angle)
    pitch = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return rz(heading) @ pitch @ rx(np.pi)


def command_pose(q, xyz, rotation, n=6, limit=.028):
    pos, actual, jac = arm(q)
    error = np.r_[xyz - pos, cv2.Rodrigues(rotation @ actual.T)[0][:, 0]]
    update = jac.T @ np.linalg.solve(jac @ jac.T + .0008 * np.eye(6), error)
    increment = update / max(n, np.max(np.abs(update)) / limit)
    return np.clip(q + n * increment, -JOINT_LIMITS, JOINT_LIMITS)


class BoltSkill:
    def reset(self, obs, commanded_q):
        self.command = np.asarray(commanded_q, dtype=float).copy()
        self.stage = "detect"
        self.done = self.failed = False
        self.reason = None
        self.stage_step = obs["step"]
        self.target = self.hole = None
        self.retries = 0
        self.regrasped = False
        self.laydown_heading = None

    def observe_part(self, obs):
        from .perception import locate_part
        part = locate_part(obs, "bolt", prior=self.target)
        if self.stage == "reobserve":
            self.laydown_heading = self.heading
        # The controlled tilt preserves azimuth. After lay-down, a partly
        # occluded head can reverse the silhouette estimate by half a turn.
        if part is not None and (self.stage == "reobserve" or self.regrasped):
            if self.laydown_heading is not None and np.cos(
                part["yaw"] + np.pi - self.laydown_heading
            ) < -.8:
                part = dict(part, yaw=part["yaw"] + np.pi)
        return part

    def observe_seat(self, obs):
        from .perception import fixture_targets
        return fixture_targets(obs)

    def advance(self, stage, step):
        self.stage = stage
        self.stage_step = step

    def stop(self, reason):
        self.failed = True
        self.reason = reason
        self.stage = "failed"
        return chunk(np.zeros(6), 1., 6)

    def act(self, obs):
        pose, step = obs["proprio"], obs["step"]
        if self.done or self.failed:
            return chunk(np.zeros(6), 1., 6)
        if self.stage == "detect":
            part, seat = self.observe_part(obs), self.observe_seat(obs)
            if part is None or seat is None:
                return self.stop("small_bolt_or_bore_unseen")
            self.target = np.asarray(part["xy"]).copy()
            self.heading = part["yaw"] + np.pi
            self.leaning = part.get("pose") == "leaning"
            self.initial_xy = self.target.copy()
            self.hole = np.asarray(seat["hole_xy"]).copy()
            self.top = seat["top_z"]
            self.advance("approach", step)
        if self.stage in ("approach", "retry"):
            p = self.observe_part(obs)
            if p is not None and np.linalg.norm(np.asarray(p["xy"]) - self.initial_xy) < (.008 if self.leaning else .022):
                change = (p["yaw"] + np.pi - self.heading + np.pi) % (2*np.pi) - np.pi
                self.target = np.asarray(p["xy"]).copy()
                if abs(change) < .8:
                    self.heading += change
        axis = np.array([np.cos(self.heading), np.sin(self.heading)])
        # The head is 25 mm from the geometric midpoint of this M16x50.
        # Centre the pads toward the head so the free shank can enter the bore.
        grasp_from_center = .018
        grasp = self.target + grasp_from_center * axis
        stage = self.stage
        heading = self.heading
        tilt = 0.
        n = 6
        if stage in ("approach", "retry", "descend", "close", "lift"):
            height = {"approach":.235, "retry":.25, "descend":.140, "close":.140, "lift":.37}[stage]
            goal = np.r_[grasp, TABLE_Z + height]
        elif stage in ("carry_out", "lay_flat", "drop", "reobserve"):
            drop_xy = self.target + .105 * axis
            if stage == "carry_out":
                goal = np.r_[drop_xy, TABLE_Z + .275]
            elif stage == "reobserve":
                goal = np.r_[drop_xy, TABLE_Z + .23]
            else:
                tilt = .94
                # Reorient the leaning bolt over free tabletop for a top-down regrasp.
                local_center = np.array([-.017, 0., .109])
                goal = np.r_[drop_xy, TABLE_Z + .034] - pitched(heading, tilt) @ local_center
        else:
            heading = np.pi / 2
            tilt = np.pi / 2 - .12 if stage != "orient" else 0.
            if stage == "pivot":
                # Keep the tip near the bore throughout the wrist turn.
                tilt *= min(1., (step - self.stage_step) / 72.)
            rotation = pitched(heading, tilt)
            # At full tilt the gripper approaches horizontally. Place the tip
            # below the mouth, then release early enough to clear the finger pads.
            tip_clearance = {"orient":.153, "pivot":.153, "align":.033,
                             "insert":-.012, "open":-.012, "retreat":.09}[stage]
            tip = np.r_[self.hole, self.top + tip_clearance]
            local_tip = np.array([-.030 - grasp_from_center, 0., .133])
            goal = tip - rotation @ local_tip
        rotation = pitched(heading, tilt)
        grip = float(stage in ("approach", "retry", "descend", "open", "retreat", "drop", "reobserve"))
        target_q = command_pose(self.command, goal, rotation, n)
        inc = (target_q - self.command) / n
        self.command = target_q
        error = np.linalg.norm(np.asarray(pose["ee_pos"]) - goal)
        actual_rot = arm(np.asarray(pose["joint_pos"]))[1]
        angle_error = np.linalg.norm(cv2.Rodrigues(rotation @ actual_rot.T)[0])
        near = error < .006 and angle_error < .12
        age = step - self.stage_step
        if stage == "close" and age >= 30:
            self.advance("lift", step)
        elif stage == "open" and age >= 30:
            self.advance("retreat", step)
        elif stage == "lift" and near:
            if pose["gripper"] > .08:
                self.advance("carry_out" if self.leaning and not self.regrasped else "orient", step)
            elif self.retries < 2:
                self.retries += 1
                self.advance("retry", step)
            else:
                return self.stop("empty_grasp")
        elif stage == "drop" and age >= 24:
            self.advance("reobserve", step)
        elif stage == "reobserve" and (near or age >= 75):
            self.target = drop_xy
            p = self.observe_part(obs)
            if p is None or np.linalg.norm(np.asarray(p["xy"])-drop_xy) > .09:
                return self.stop("unable_to_reacquire_after_regrasp")
            self.target = np.asarray(p["xy"]).copy()
            self.heading = p["yaw"] + np.pi
            self.leaning = False
            self.initial_xy = self.target.copy()
            self.regrasped = True
            self.advance("approach", step)
        elif stage == "insert" and age >= 36:
            self.advance("open", step)
        elif stage == "retreat" and age >= 36:
            self.advance("finished", step)
            self.done = True
        elif (near and stage not in ("close", "open", "drop") and (stage != "pivot" or age >= 72)):
            sequence = {"retry":"approach","approach":"descend","descend":"close",
                        "carry_out":"lay_flat","lay_flat":"drop","orient":"pivot","pivot":"align","align":"insert","insert":"open","retreat":"finished"}
            self.advance(sequence[stage], step)
            if self.stage == "finished":
                self.done = True
        elif stage == "pivot" and age >= 108:
            # The last few millimetres at the high standoff can be unreachable
            # on this elbow branch; the lower alignment waypoint is reachable.
            self.advance("align", step)
        elif stage == "lay_flat" and age >= 96:
            self.advance("drop", step)
        elif age >= 150:
            return self.stop("waypoint_timeout_" + stage)
        return chunk(inc, grip, n)
