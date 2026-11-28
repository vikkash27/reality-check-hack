"""Pick the M30 nut from a public camera estimate and lower it into its matching pocket."""
from __future__ import annotations

import math

import cv2
import numpy as np

from kinematics import TABLE_Z, arm, on_plane, rx, rz, servo, wrist_camera
from vision import decode

HEX_PERIOD = math.pi / 3
FINGER_REACH = .1146
LIMITS = np.array([2 * math.pi, 2 * math.pi, math.radians(160), 2 * math.pi, 2 * math.pi, 2 * math.pi])


def equivalent(angle, reference, period=HEX_PERIOD):
    """Select the closest symmetry-equivalent flat normal to the reference."""
    return reference + (angle - reference + period / 2) % period - period / 2


def packet(rows):
    return {"type": "action_chunk", "actions": [
        {"type": "joint_delta", "values": dq.tolist(), "gripper": grip} for dq, grip in rows
    ]}


def flat_rim(obs, prior, width=.046, height=.0256):
    """Register the six upper flats in the wrist image to the M30 drawing."""
    image = decode(obs["images"]["wrist"]).astype(np.int16)
    camera = wrist_camera(obs["proprio"])
    neutral = np.ptp(image, axis=2) < 50
    gray = image.mean(2)
    headings = np.arange(60) * math.pi / 180
    angles = headings[:, None] + np.arange(6) * HEX_PERIOD
    normals = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    best = None
    for level in (105, 130, 155, 180):
        mask = (neutral & (gray > level)).astype(np.uint8)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for idx, contour in enumerate(contours):
            if hierarchy[0, idx, 2] < 0 or cv2.contourArea(contour) < 90:
                continue
            world = on_plane(contour[:, 0], camera, TABLE_Z + height)[:, :2]
            xy = (world.max(0) + world.min(0)) / 2
            if np.linalg.norm(xy - prior) > .024 or np.any(np.abs(np.ptp(world, axis=0) - .050 * width / .046) > .010):
                continue
            support = ((world - xy) @ normals.transpose(0, 2, 1)).max(axis=1)
            err = np.sqrt(np.mean((support - width / 2) ** 2, axis=1))
            i = int(err.argmin())
            if err[i] < .002 and (best is None or err[i] < best[0]):
                # Refine the centre using the midpoint of opposite supporting lines.
                half_diffs = (support[i, :3] - support[i, 3:]) / 2
                shift = np.linalg.lstsq(normals[i, :3], half_diffs, rcond=None)[0]
                best = err[i], xy + shift, headings[i]
    return None if best is None else best[1:]


class NutSkill:
    """The router supplies the commanded joint target on entry, including after another skill."""

    half_height = .0128
    pinch_height = .015
    nut_size = 30

    def reset(self, obs, commanded_q):
        from .perception import fixture_targets, locate_part
        self.command = np.array(commanded_q, dtype=float, copy=True)
        self.stage = "observe"
        self.start = int(obs["step"])
        self.done = self.failed = False
        self.reason = ""
        self.last_step = self.last_packet = None
        destination = fixture_targets(obs)
        part = locate_part(obs, "nut")
        self.attempt = 0
        self.refined = False
        self.pose = "unknown"
        if part is None or destination is None:
            self._fail("nut or matching pocket unobserved")
            return
        self.xy = np.array(part["xy"], dtype=float)
        self.nut_yaw = float(part["yaw"])
        self.pose = part["pose"]
        self.pocket = np.array(destination["pocket_xy"])
        self.top_z = destination["top_z"]
        self.pocket_yaw = destination["pocket_yaw"]
        palm_x = arm(self.command)[1][:2, 0]
        self.heading = math.atan2(palm_x[1], palm_x[0])
        self.place_heading = self.heading
        self.push = np.zeros(2)
        self.side_xy = self.xy.copy()
        self.edge_yaw = self.nut_yaw if self.pose == "on_edge" else None
        self.place_xy = self.pocket.copy()
        self.held = np.array([0., 0., FINGER_REACH])

    def _fail(self, reason):
        self.failed, self.reason, self.stage = True, reason, "failed"

    def _enter(self, stage, step):
        self.stage, self.start = stage, step

    def _move(self, measured, goal, heading, grip, max_steps=8):
        # Track small Cartesian subgoals. Measured-vs-commanded error compensates
        # for the arm's gravitational deflection on precision alignment moves.
        planned, _, _ = arm(self.command)
        measured_bias = np.clip(planned - measured, -.006, .006)
        target = goal + (measured_bias if self.stage in ("descend", "lower") else 0)
        rows = []
        for _ in range(max_steps):
            dq = servo(self.command, target, heading)
            peak = max(.001, np.max(np.abs(dq)))
            dq *= min(.22, .025 / peak)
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

    def _advance(self, obs):
        from .perception import locate_part
        if self.failed or self.done:
            return packet([(np.zeros(6), 1.)] * 12)
        step = int(obs["step"])
        state = obs["proprio"]
        ee = np.array(state["ee_pos"])
        elapsed = step - self.start
        if self.nut_size != 30 and self.stage in ("observe", "reobserve"):
            self.refined = False
        if self.stage in ("observe", "reobserve") and np.linalg.norm(ee[:2] - self.xy) < .085:
            if self.nut_size == 30:
                part = locate_part(obs, "nut", prior=self.xy)
            else:
                from kit_choice import wrist_pose
                part = wrist_pose(obs, self.xy, self.nut_size)
                # Require current wrist evidence even when a side view suggested an edge.
                self.edge_yaw = None
            if part is not None and part["source"] == "wrist":
                self.xy, self.nut_yaw = np.asarray(part["xy"]), float(part["yaw"])
                if self.stage == "observe" and self.nut_size == 30:
                    self.xy = .55 * self.xy + .45 * self.side_xy
                self.pose = part["pose"]
                self.refined = True
        grasp_z = TABLE_Z + FINGER_REACH + self.pinch_height
        release_z = self.top_z + self.held[2] + self.half_height + .005
        push_start = self.xy - .064 * self.push
        push_end = self.xy + .025 * self.push
        where = {
            "observe": (self.xy, TABLE_Z + .285, self.heading, 1.),
            "reobserve": (self.xy, TABLE_Z + .285, self.heading, 1.),
            "push_approach": (push_start, TABLE_Z + .21, self.heading, 0.),
            "push_down": (push_start, TABLE_Z + .166, self.heading, 0.),
            "push_across": (push_end, TABLE_Z + .166, self.heading, 0.),
            "push_up": (push_end, TABLE_Z + .29, self.heading, 0.),
            "orient": (self.xy, TABLE_Z + .231, self.heading, 1.),
            "descend": (self.xy, grasp_z, self.heading, 1.),
            "close": (self.xy, grasp_z, self.heading, 0.),
            "lift": (self.xy, TABLE_Z + .294, self.heading, 0.),
            "transfer": (self.place_xy, self.top_z + .207, self.place_heading, 0.),
            "lower": (self.place_xy, release_z, self.place_heading, 0.),
            "release": (self.place_xy, release_z, self.place_heading, 1.),
            "retreat": (self.place_xy, release_z + .113, self.place_heading, 1.),
        }
        xy, z, angle, grip = where[self.stage]
        goal = np.r_[xy, z]
        dist = np.linalg.norm(ee - goal)
        # Holds happen at the settled command, preventing a sudden unloading/chase
        # when contact changes after the fingers close or open.
        if self.stage in ("close", "release"):
            response = packet([(np.zeros(6), grip)] * 8)
        else:
            response = self._move(ee, goal, angle, grip)
        if self.stage == "close" and elapsed >= 24:
            w, x, y, z = state["ee_quat"]
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            palm = np.eye(3) + 2 * (w * skew + skew @ skew)
            self.held = palm.T @ (np.r_[self.xy, TABLE_Z + self.half_height] - ee)
            self.place_xy = self.pocket - (rz(self.place_heading) @ rx(math.pi) @ self.held)[:2]
            self._enter("lift", step + 8)
        elif self.stage == "release" and elapsed >= 24:
            self._enter("retreat", step + 8)
        elif self.stage not in ("close", "release") and (dist < .004 or elapsed > 108):
            if dist > .014:
                self._fail(f"{self.stage} waypoint unreachable")
            elif self.stage in ("observe", "reobserve"):
                if not self.refined:
                    self._fail("no local wrist refinement")
                elif self.pose == "on_edge" or self.edge_yaw is not None:
                    if self.attempt >= 2:
                        self._fail("edge nut remained upright after two pushes")
                    else:
                        axis = self.edge_yaw if self.edge_yaw is not None else self.nut_yaw
                        self.push = np.array([math.cos(axis), math.sin(axis)])
                        if self.push[0] < 0:
                            self.push *= -1
                        self.heading = equivalent(axis + math.pi / 2, self.heading, math.pi)
                        self.attempt += 1
                        self._enter("push_approach", step + 8)
                else:
                    rim = flat_rim(obs, self.xy) if self.nut_size == 30 else None
                    if rim is not None:
                        self.xy, self.nut_yaw = rim
                    self.heading = equivalent(self.nut_yaw + math.pi / 2, self.heading)
                    self.place_heading = self.heading + equivalent(self.pocket_yaw - self.nut_yaw, 0)
                    self._enter("orient", step + 8)
            elif self.stage == "push_up":
                self.xy = self.xy + self.push * .042
                self.refined = False
                self.edge_yaw = None
                self._enter("reobserve", step + 8)
            elif self.stage == "lift":
                if state["gripper"] < .10:
                    self._fail("empty gripper after lift")
                else:
                    self._enter("transfer", step + 8)
            elif self.stage == "retreat":
                self.done, self.stage = True, "done"
            else:
                after = {
                    "push_approach": "push_down", "push_down": "push_across",
                    "push_across": "push_up", "orient": "descend", "descend": "close",
                    "transfer": "lower", "lower": "release",
                }
                self._enter(after[self.stage], step + 8)
        return response
