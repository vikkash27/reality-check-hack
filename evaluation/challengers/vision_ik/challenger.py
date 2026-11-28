"""Practice-only one-task bolt approach, grasp and lift."""
import numpy as np
from rc_sdk.policy import Policy

from kinematics import HOME, TABLE_Z, arm, servo
from vision import decode, side_target, wrist_target


JOINT_LIMITS = np.array([2*np.pi, 2*np.pi, np.deg2rad(160), 2*np.pi, 2*np.pi, 2*np.pi])


def chunk(delta, grip, n):
    action = {"type": "joint_delta", "values": list(delta), "gripper": grip}
    return {"type": "action_chunk", "actions": [action] * n}


class VisionIK(Policy):
    def load(self):
        self.episode = None
        self.responses = {}

    def act(self, obs):
        episode, step = obs["episode_id"], obs["step"]
        if self.episode == episode and step in self.responses:
            return self.responses[step]
        if self.episode != episode:
            self.episode = episode
            self.responses = {}
            self.stage = "detect"
            self.command = HOME.copy()
            self.target = None
        response = self.advance(obs)
        self.responses[step] = response
        return response

    def advance(self, obs):
        words = obs["instruction"].lower().split()
        if "bolt" not in words or "tray" not in obs["instruction"].lower():
            return chunk(np.zeros(6), 1., 16)
        state = obs["proprio"]
        measured = np.asarray(state["ee_pos"])
        if self.stage == "detect":
            self.target = side_target(decode(obs["images"]["right"]), decode(obs["goal"]["right"]))
            if self.target is None:
                self.stage = "missing"
            else:
                self.stage = "approach"
                palm_x = arm(self.command)[1][:, 0]
                self.heading = np.arctan2(palm_x[1], palm_x[0])
                self.refined = False
        if self.stage in ("missing", "finished"):
            return chunk(np.zeros(6), float(self.stage == "missing"), 16)
        if self.stage == "approach":
            detection = wrist_target(decode(obs["images"]["wrist"]), state, self.target)
            if detection is not None:
                self.target, angle = detection
                # Parallel-jaw symmetry allows the nearer orientation.
                self.heading += (angle - self.heading + np.pi / 2) % np.pi - np.pi / 2
                self.refined = True
        heights = {"approach": .22, "descend": .11, "close": .11, "lift": .29}
        goal = np.r_[self.target, TABLE_Z + heights[self.stage]]
        near = np.linalg.norm(goal - measured) < .012
        grip = float(self.stage in ("approach", "descend"))
        delta = servo(self.command, goal, self.heading)
        n = 6
        increment = delta / max(n, np.max(np.abs(delta)) / .029)
        next_command = np.clip(self.command + n * increment, -JOINT_LIMITS, JOINT_LIMITS)
        increment = (next_command - self.command) / n
        self.command = next_command
        if near:
            if self.stage == "approach":
                self.stage = "descend" if self.refined else "missing"
            elif self.stage == "descend":
                self.stage = "close"
                self.close_step = obs["step"]
            elif self.stage == "close" and obs["step"] - self.close_step >= 24:
                self.stage = "lift"
            elif self.stage == "lift":
                self.stage = "finished"
        return chunk(increment, grip, n)
