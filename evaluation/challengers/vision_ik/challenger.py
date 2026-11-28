"""Camera-only bolt/washer pickup and tray placement; native-practice challenger."""
import numpy as np
from rc_sdk.policy import Policy

from kinematics import HOME, TABLE_Z, arm, servo
from vision import decode, side_target, wrist_target, wrist_washer
from tray import detect_tray
from parameters import load_parameters


JOINT_LIMITS = np.array([2*np.pi, 2*np.pi, np.deg2rad(160), 2*np.pi, 2*np.pi, 2*np.pi])


def chunk(delta, grip, n):
    action = {"type": "joint_delta", "values": list(delta), "gripper": grip}
    return {"type": "action_chunk", "actions": [action] * n}


class VisionIK(Policy):
    def load(self):
        self.parameters = load_parameters()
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
            self.stage_step = step
            self.retries = 0
        response = self.advance(obs)
        self.responses[step] = response
        return response

    def advance(self, obs):
        words = obs["instruction"].lower().split()
        washer = "washer" in words
        if not ("bolt" in words or washer) or "tray" not in obs["instruction"].lower():
            return chunk(np.zeros(6), 1., 16)
        if washer and self.parameters.washer is None:
            # Legacy schema-1 snapshots deliberately retain bolt-only behavior.
            return chunk(np.zeros(6), 1., 16)
        state = obs["proprio"]
        measured = np.asarray(state["ee_pos"])
        if self.stage == "detect":
            current, goal = decode(obs["images"]["right"]), decode(obs["goal"]["right"])
            self.target = (wrist_washer(decode(obs["images"]["wrist"]), state, None)
                           if washer else side_target(current, goal))
            destination = detect_tray(current, goal, goal_wrist=decode(obs["goal"]["wrist"]),
                                      goal_arm_q=self.parameters.goal_arm_q)
            if self.target is None or destination is None:
                self.stage = "missing"
            else:
                self.tray, self.tray_heading = destination
                self.stage = "approach"
                palm_x = arm(self.command)[1][:, 0]
                self.heading = np.arctan2(palm_x[1], palm_x[0])
                self.refined = False
        if self.stage in ("missing", "finished"):
            return chunk(np.zeros(6), 1., 16)
        if self.stage == "approach":
            wrist = decode(obs["images"]["wrist"])
            if washer:
                centre = wrist_washer(wrist, state, self.target)
                detection = None if centre is None else (centre, self.heading)
            else:
                detection = wrist_target(wrist, state, self.target)
            if detection is not None:
                self.target, angle = detection
                # Parallel-jaw symmetry allows the nearer orientation.
                self.heading += (angle - self.heading + np.pi / 2) % np.pi - np.pi / 2
                self.refined = True
        # The open fingertips extend 115 mm below the palm. Keep them above
        # the table at grasp, and above the 22 mm tray rim at release.
        heights, control = self.parameters.heights, self.parameters.control
        if washer:
            grasp, release = self.parameters.washer["grasp_m"], self.parameters.washer["release_m"]
            heights = heights | {"descend": grasp, "close": grasp,
                                 "lower": release, "release": release}
        placing = self.stage in ("transfer", "lower", "release", "retreat")
        xy = self.tray if placing else self.target
        goal = np.r_[xy, TABLE_Z + heights[self.stage]]
        heading = self.heading
        if placing:
            # A washer has no preferred yaw. Open along the tray's long axis
            # so the spreading fingers clear the adjacent tall fixture block.
            destination_heading = self.tray_heading + (np.pi / 2 if washer else 0.)
            heading += (destination_heading - heading + np.pi / 2) % np.pi - np.pi / 2
        tolerance = (self.parameters.washer["near_m"]
                     if washer and self.stage == "descend" else control["near_m"])
        near = np.linalg.norm(goal - measured) < tolerance
        grip = float(self.stage in ("approach", "descend", "release", "retreat", "retry"))
        delta = servo(self.command, goal, heading)
        n = int(control["chunk_steps"])
        increment = delta / max(n, np.max(np.abs(delta)) / control["max_increment_rad"])
        next_command = np.clip(self.command + n * increment, -JOINT_LIMITS, JOINT_LIMITS)
        increment = (next_command - self.command) / n
        self.command = next_command
        elapsed = obs["step"] - self.stage_step
        previous = self.stage
        # Closing/opening changes contact and measured palm height. Once the
        # preceding move reached its waypoint, these are timed holds; requiring
        # the palm to stay within the move tolerance can deadlock a good grasp.
        if self.stage == "close" and elapsed >= control["close_steps"]:
            self.stage = "lift"
        elif self.stage == "release" and elapsed >= control["release_steps"]:
            self.stage = "retreat"
        elif near:
            if self.stage == "approach":
                self.stage = "descend" if self.refined else "missing"
            elif self.stage == "descend":
                self.stage = "close"
            elif self.stage == "lift":
                # A fully closed empty gripper is evidence to reacquire.
                self.stage = "transfer" if state.get("gripper", 0.) > control["occupied_gripper"] else "retry"
            elif self.stage == "transfer":
                self.stage = "lower"
            elif self.stage == "lower":
                self.stage = "release"
            elif self.stage == "retreat":
                self.stage = "finished"
            elif self.stage == "retry":
                self.retries += 1
                # The arm has moved since the goal photo. Re-differencing the
                # whole side view here can mistake the arm for a new object.
                # Reacquire locally in the live wrist image around the prior.
                self.refined = False
                self.stage = "approach" if self.retries <= control["max_retries"] else "missing"
        # Do not keep pushing when contact prevents a waypoint being reached.
        if elapsed > control["timeout_steps"] and self.stage == previous and previous not in ("release", "retreat", "retry"):
            self.stage = "retry"
        elif elapsed > control["timeout_steps"] and self.stage == previous and previous in ("release", "retreat", "retry"):
            self.stage = "missing"
        if self.stage != previous:
            self.stage_step = obs["step"]
        return chunk(increment, grip, n)
