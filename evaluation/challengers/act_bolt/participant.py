"""ACT pickup followed by a one-way transition to frozen public-camera transport."""

import copy
import os
from pathlib import Path

import numpy as np
from bolt_transport.controller import BoltTransport
from challenger import JOINT_LIMITS
from kinematics import HOME, TABLE_Z, arm
from parameters import load_parameters
from rc_sdk.policy import Policy
from tray import detect_tray
from vision import decode

DISTAL_REACH_M = np.array([1.8, 1.8, 1.2, 0.60, 0.42, 0.15])


class PickupAndTransport(Policy):
    def load(self):
        from training.act_bolt.participant import Participant

        pickup = Participant()
        pickup.load()
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        self.configure(pickup, load_parameters(root / "geometry").goal_arm_q)

    def configure(self, pickup, goal_camera_q):
        self.pickup = pickup
        self.goal_camera_q = goal_camera_q
        self.episode = None

    def _reset(self, obs):
        if obs["step"] != 0:
            raise ValueError("New episode must begin at step zero")
        self.episode = obs["episode_id"]
        self.target = HOME.copy()
        self.cache = {}
        self.expected = 0
        self.closed_at = None
        self.close_floor = None
        self.last_grip_ceiling = 1.0
        self.executor = None
        self.stage = "act_pickup"
        self.tray = detect_tray(
            decode(obs["images"]["right"]),
            decode(obs["goal"]["right"]),
            goal_wrist=decode(obs["goal"]["wrist"]),
            goal_arm_q=self.goal_camera_q,
        )

    def _grasp_observed(self, obs):
        if self.closed_at is None or self.tray is None:
            return False
        palm_z = obs["proprio"]["ee_pos"][2]
        self.close_floor = min(self.close_floor, palm_z)
        return (
            obs["step"] - self.closed_at >= 12
            and self.close_floor <= TABLE_Z + 0.240
            and palm_z - self.close_floor >= 0.035
            and 0.12 <= obs["proprio"]["gripper"] <= 0.82
            # An empty gripper tracks a partial-close request. Require a
            # measured obstruction beyond every grip setpoint of the last chunk.
            and obs["proprio"]["gripper"] - self.last_grip_ceiling >= 0.10
        )

    def _take_transport(self, obs):
        # Start the champion's high-clearance transport from the commanded
        # target actually transmitted, at the current palm XY. No shadow moves.
        transport = BoltTransport()
        transport.stage = "high"
        transport.stage_step = obs["step"]
        transport.command = self.target.copy()
        transport.target = np.array(obs["proprio"]["ee_pos"][:2])
        transport.axis = np.zeros(2)  # high is directly over the current grasp
        rotation = arm(self.target)[1]
        transport.heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        transport.tray, transport.tray_heading = self.tray
        self.executor = transport

    def _transmit(self, response, obs):
        actions = response["actions"]
        if not 1 <= len(actions) <= 16:
            raise ValueError("Invalid chunk length")
        sent = []
        for i, row in enumerate(actions):
            delta = np.array(row["values"], dtype=float)
            grip = float(row["gripper"])
            if (
                delta.shape != (6,)
                or not np.isfinite(delta).all()
                or not 0 <= grip <= 1
            ):
                raise ValueError("Invalid participant action")
            # Bound each sent increment by the joint limits and a conservative
            # TCP/elbow displacement bound derived from all distal link lengths.
            # Scaling is rarely active and prevents hidden speed scaling by the engine.
            delta = (
                np.clip(
                    self.target + np.clip(delta, -0.05, 0.05),
                    -JOINT_LIMITS,
                    JOINT_LIMITS,
                )
                - self.target
            )
            max_displacement = float(DISTAL_REACH_M @ np.abs(delta))
            if max_displacement > 0.074:
                # Only the first two axes move the elbow origin, within
                # .613 * (abs(dq0) + abs(dq1)) <= .0613 m per row.
                tcp_jacobian = arm(self.target + delta)[2][:3]
                if np.linalg.norm(tcp_jacobian @ delta) > 0.074:
                    delta *= 0.074 / max_displacement
            self.target += delta
            sent.append(
                {"type": "joint_delta", "values": delta.tolist(), "gripper": grip}
            )
            if self.executor is None:
                if grip > 0.22:
                    self.closed_at = self.close_floor = None
                elif self.closed_at is None:
                    self.closed_at = obs["step"] + i
                    self.close_floor = obs["proprio"]["ee_pos"][2]
        self.last_grip_ceiling = max(row["gripper"] for row in sent)
        if self.executor is not None:
            self.executor.command = self.target.copy()
        return {"type": "action_chunk", "actions": sent}

    def act(self, obs):
        if self.episode != obs["episode_id"]:
            self._reset(obs)
        step = obs["step"]
        if step in self.cache:
            return copy.deepcopy(self.cache[step])
        if step != self.expected:
            raise ValueError("Missing applied action prefix")
        if self.executor is None and self._grasp_observed(obs):
            self._take_transport(obs)
        if self.executor is None:
            response = self.pickup.act(obs)
        else:
            self.stage = "transport_" + self.executor.stage
            response = self.executor._head_grasp(obs)
        result = self._transmit(response, obs)
        self.cache[step] = copy.deepcopy(result)
        self.expected = step + len(result["actions"])
        return result

    def diagnostics(self):
        return {"stage": self.stage}
