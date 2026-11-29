"""Camera-guided transport of the M30 bolt to the open tray."""
import math

import numpy as np

from challenger import JOINT_LIMITS, VisionIK, chunk
from kinematics import TABLE_Z, servo
from tray import detect_tray
from vision import decode

from .pose import estimate


class BoltTransport(VisionIK):
    def load(self):
        super().load()
        # Open before the fingertips wedge on the 22 mm tray lip. The M30 is
        # still held above the tray at this palm height across the three starts.
        self.parameters.heights.update(lower=.190, release=.190, retreat=.28)

    def advance(self, obs):
        if self.stage == "detect":
            words = obs["instruction"].lower().split()
            self.lean = None
            if "bolt" in words and "tray" in obs["instruction"].lower():
                part = estimate(obs)
                if part is not None and part["pose"] == "leaning":
                    self.lean = part
                    tray = detect_tray(None, None, goal_wrist=decode(obs["goal"]["wrist"]),
                                       goal_arm_q=self.parameters.goal_arm_q)
                    if tray is not None:
                        self.tray, self.tray_heading = tray
                        self.heading = part["heading"]
                        self.axis = np.array([math.cos(self.heading), math.sin(self.heading)])
                        # Grip the exposed shank toward the head, outside the fixture.
                        self.target = part["body_xy"] + .024 * math.cos(1.03) * self.axis
                        self.stage = "head_approach"
                    else:
                        self.lean = None
        if self.lean is None:
            return super().advance(obs)
        return self._head_grasp(obs)

    def _head_grasp(self, obs):
        pose = obs["proprio"]
        if self.stage in ("finished", "missing"):
            return chunk(np.zeros(6), 1., 16)
        # Extract diagonally off the supporting face before travelling across it.
        outside = self.target + .060 * self.axis
        waypoints = {
            "head_approach": (self.target, .285, 1.),
            "head_descend": (self.target, .164, 1.),
            "head_close": (self.target, .164, 0.),
            "extract": (outside, .245, 0.),
            "high": (outside, .335, 0.),
            "transfer": (self.tray, .335, 0.),
            "lower": (self.tray, .191, 0.),
            "release": (self.tray, .191, 1.),
            "retreat": (self.tray, .285, 1.),
        }
        xy,z,grip = waypoints[self.stage]
        goal = np.r_[xy,TABLE_Z+z]
        heading = self.heading
        if self.stage in ("transfer","lower","release","retreat"):
            heading += (self.tray_heading-heading+np.pi/2)%np.pi-np.pi/2
        n = 6
        if self.stage in ("head_close","release"):
            inc = np.zeros(6)
        else:
            dq = servo(self.command,goal,heading)
            cmd = self.command+dq/max(1.,np.max(np.abs(dq))/(.028*n))
            cmd = np.clip(cmd,-JOINT_LIMITS,JOINT_LIMITS)
            inc = (cmd-self.command)/n
            self.command = cmd
        elapsed = obs["step"]-self.stage_step
        near = np.linalg.norm(goal-pose["ee_pos"])<.007
        stage = self.stage
        if stage=="head_close" and elapsed>=30:
            self.stage="extract"
        elif stage=="release" and elapsed>=24:
            self.stage="retreat"
        elif stage not in ("head_close","release"):
            if near:
                if stage=="high" and pose["gripper"]<.12:
                    self.stage="missing"
                else:
                    self.stage={"head_approach":"head_descend","head_descend":"head_close","extract":"high",
                                "high":"transfer","transfer":"lower","lower":"release","retreat":"finished"}[stage]
            elif elapsed>=120:
                self.stage="missing"
        if self.stage!=stage:
            self.stage_step=obs["step"]
        return chunk(inc,grip,n)
