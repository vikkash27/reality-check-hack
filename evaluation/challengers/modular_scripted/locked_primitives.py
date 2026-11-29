"""Use the pinned public motion primitives after live part and seat assignment."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

ASSET_HASHES = {
    "calibration.npz": "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060",
    "config.json": "1b26003df8de81bf0759dc4ce33142e23464eaf5350ada084bf5274695da6ef5",
}
_OPERATIONS = {
    ("bolt_m30x100", "tray", "any"): "bolt_tray",
    ("washer_m33", "tray", "any"): "washer_tray",
    ("bolt_m16x50", "bore_m16", "inserted"): "bore",
    ("nut_m30", "hex_m30", "inserted"): "pocket",
}


def require_frozen_assets(root):
    root = Path(root)
    for name, digest in ASSET_HASHES.items():
        path = root / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or changed frozen primitive calibration {name}")


def locked_skill(assignment, command, obs, transform, protect_pocket):
    operation = _OPERATIONS.get(
        (assignment.source_class, assignment.seat_name, assignment.target_pose)
    )
    if operation is None or assignment.support_class is not None:
        return None
    if operation == "bolt_tray":
        from bolt_transport.controller import BoltTransport

        primitive = BoltTransport()
        primitive.load()
        advance = primitive.advance
    elif operation == "washer_tray":
        from washer import WasherTray

        primitive = WasherTray()
        primitive.load()
        advance = primitive.washer_step
    elif operation == "bore":
        from fixture.bolt_identity import IdentityBoltSkill
        from fixture.clearance import ClearanceBoltSkill

        primitive = ClearanceBoltSkill() if protect_pocket else IdentityBoltSkill()
        advance = primitive.act
    else:
        from fixture.nut import NutSkill

        primitive = NutSkill()
        advance = primitive.act
    if operation.endswith("_tray"):
        primitive.command = np.array(command, dtype=float, copy=True)
        primitive.stage = "detect"
        primitive.stage_step = obs["step"]
        primitive.target = None
        primitive.retries = 0
    else:
        primitive.reset(obs, command)
    return LockedSkill(primitive, advance, assignment, transform, operation)


class LockedSkill:
    """Adapt immutable command chunks to the common skill lifecycle."""

    needs_fresh_views = False
    needs_wrist_view = False
    locked_motion = True

    def __init__(self, primitive, advance, assignment, transform, operation):
        self.primitive = primitive
        self.advance = advance
        self.assignment = assignment
        self.rotation, self.translation = transform
        self.operation = operation
        self.grip = 1.0
        self.done = self.failed = False
        self.reason = None
        self.first = True
        self.retries = 0
        self.bound = None

    @property
    def stage(self):
        return self.primitive.stage

    def sync_command(self, target):
        self.primitive.command = target.copy()

    def _bound_to_scene(self):
        rotation, translation = self.rotation, self.translation
        if self.operation == "pocket":
            source = self.primitive.xy
            seat = self.primitive.pocket
        else:
            source = self.primitive.target
            seat = (
                self.primitive.tray
                if self.operation.endswith("_tray")
                else self.primitive.hole
            )
        measured_source = (
            rotation @ np.asarray(self.assignment.source_xyz) + translation
        )
        if np.linalg.norm(np.asarray(source) - measured_source[:2]) > 0.045:
            return False
        if self.operation.endswith("_tray"):
            from .generic_skills import TRAY_INNER

            tray_point = rotation.T @ (np.r_[seat, translation[2]] - translation)
            return np.all(tray_point[:2] >= TRAY_INNER[0]) and np.all(
                tray_point[:2] <= TRAY_INNER[1]
            )
        measured_seat = rotation @ np.asarray(self.assignment.target_xyz) + translation
        return np.linalg.norm(np.asarray(seat) - measured_seat[:2]) <= 0.018

    def _hold(self):
        action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": self.grip}
        return {"type": "action_chunk", "actions": [action] * 6}

    def act(self, obs, _views, _transform, act_seconds):
        # The frozen bolt executor requires this legacy field to enter its
        # motion routine. Its actual routing and targets come from the bound
        # part, seat and six current/goal observations supplied above.
        if self.operation == "bolt_tray":
            obs = dict(obs, instruction="Put the bolt in the tray.")
        response = self.advance(obs)
        primitive_failed = getattr(self.primitive, "failed", False) or self.stage in {
            "failed",
            "missing",
        }
        if self.first and not primitive_failed:
            self.bound = bool(self._bound_to_scene())
        self.first = False
        if primitive_failed or self.bound is False:
            self.failed = True
            self.reason = getattr(self.primitive, "reason", None) or (
                "locked_primitive_unobserved"
                if primitive_failed
                else "locked_geometry_disagrees"
            )
            return self._hold()
        primitive_retries = max(
            getattr(self.primitive, "retries", 0), getattr(self.primitive, "attempt", 0)
        )
        if primitive_retries > self.retries:
            self.retries = primitive_retries
            if not self.retry.request(obs["step"], act_seconds):
                self.failed = True
                self.reason = "locked_retry_budget"
                return self._hold()
        self.grip = response["actions"][-1]["gripper"]
        self.done = bool(
            getattr(self.primitive, "done", False) or self.stage == "finished"
        )
        return response
