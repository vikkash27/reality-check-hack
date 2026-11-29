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


def observed_fixture_parts(obs, transform):
    """Supplement specific legacy fixture capabilities using paired RGB geometry."""
    from fastener_goals.grounding import inventory
    from fixture.perception import _project, fixture_targets
    from kinematics import TABLE_Z, on_plane
    from kit_choice import kit_models
    from vision import decode

    from .generic_skills import BOLTS, FLAT_PARTS
    from .goal_assignment import SEATS, Part

    rows, tripod = inventory(obs, kit_models())
    seats = fixture_targets(obs)
    if tripod is None or seats is None:
        return {}, {}
    rotation, translation = transform
    candidates = {}
    duplicates = set()
    moving = set()
    for row in rows:
        variants = (
            [name for name in BOLTS if name.startswith(f"bolt_m{row.size}x")]
            if row.kind == "bolt"
            else [f"{row.kind}_m{row.size}"]
        )
        if len(variants) != 1 or not np.isfinite(row.xy).all() or row.error_px > 3.0:
            continue
        name = variants[0]
        if name in candidates:
            duplicates.add(name)
            continue
        if name in BOLTS:
            height = BOLTS[name][3]
        elif name in FLAT_PARTS:
            height = FLAT_PARTS[name][0] / 2
        else:
            continue
        center = rotation.T @ (np.r_[row.xy, TABLE_Z + height] - translation)
        candidates[name] = Part(center, 0.55, [])
        if row.changed > 0.40:
            moving.add(name)

    current = {
        name: part for name, part in candidates.items() if name not in duplicates
    }
    if not current:
        return {}, {}
    after = decode(obs["goal"]["right"]).astype(np.int16)
    before = decode(obs["images"]["right"]).astype(np.int16)
    added_metal = (
        (np.ptp(after, axis=2) < 48)
        & (after.mean(axis=2) > 80)
        & (np.linalg.norm(after - before, axis=2) > 25)
    )
    goals = {}
    for name, seat, target_key in (
        ("bolt_m16x50", "bore_m16", "hole_xy"),
        ("nut_m30", "hex_m30", "pocket_xy"),
    ):
        if name not in current or name not in moving:
            continue
        target = np.r_[seats[target_key], seats["top_z"]]
        registered = rotation @ np.asarray(SEATS[seat]) + translation
        if np.linalg.norm(target - registered) > 0.018:
            continue
        top = target[2] + 0.008
        uv = _project(np.r_[target[:2], top], tripod)
        if not np.isfinite(uv).all():
            continue
        u, v = np.rint(uv).astype(int)
        if not (8 <= u < 632 and 8 <= v < 352):
            continue
        pixels = np.argwhere(added_metal[v - 7 : v + 8, u - 7 : u + 8])
        if len(pixels) < (6 if name in BOLTS else 14):
            continue
        center_uv = pixels[:, ::-1].mean(axis=0) + [u - 7, v - 7]
        center = on_plane(center_uv, tripod, top)[0]
        if (
            not np.isfinite(center).all()
            or np.linalg.norm(center[:2] - target[:2]) > 0.014
        ):
            continue
        goals[name] = Part(rotation.T @ (center - translation), 0.55, [])
    return current, goals


def _ground_archived_fixture(assignment, obs, transform, operation):
    """Use the archived detailed shape fit when its default locator abstains."""
    from fastener_goals.grounding import Placement, inventory
    from fixture.perception import _fit, fixture_targets
    from kit_choice import kit_models

    rotation, translation = transform
    live_source = rotation @ np.asarray(assignment.source_xyz) + translation
    live_target = rotation @ np.asarray(assignment.target_xyz) + translation
    kind, size = ("nut", 30) if operation == "pocket" else ("bolt", 16)
    target_key = "pocket_xy" if operation == "pocket" else "hole_xy"
    yaw_key = "pocket_yaw" if operation == "pocket" else "fixture_yaw"
    seats = fixture_targets(obs)
    if seats is None or np.linalg.norm(seats[target_key] - live_target[:2]) > 0.018:
        return None
    inventory_rows, tripod = inventory(obs, kit_models())
    matching = [
        row
        for row in inventory_rows
        if row.kind == kind
        and row.size == size
        and row.changed > 0.40
        and np.linalg.norm(row.xy - live_source[:2]) <= 0.045
    ]
    if len(matching) != 1:
        return None
    source = matching[0]
    fit = _fit(source.pixels, tripod, kind, "side", obs)
    if fit is None or np.linalg.norm(fit["xy"] - live_source[:2]) > 0.045:
        return None
    return Placement(
        kind,
        assignment.seat_name,
        fit,
        source,
        seats[target_key],
        seats[yaw_key],
        seats["top_z"],
    )


_FIXTURE_OPERATIONS = {
    "bore_m16": ("bolt_m16x50", "bolt", "hole_xy"),
    "hex_m30": ("nut_m30", "nut", "pocket_xy"),
}


def fixture_sequence(
    obs, command, transform, current, *, completed=(), allow_single=False
):
    """Bind two independent observed fasteners before starting their archived motions."""
    from fixture.intent import route_instruction
    from fixture.perception import fixture_targets, locate_part
    from kinematics import TABLE_Z

    from .goal_assignment import SEATS, Assignment, _selectors_match

    plan = route_instruction(obs["instruction"])
    if (
        not plan.ok
        or plan.decoys
        or len(plan.steps) not in ((1, 2) if allow_single else (2,))
    ):
        return None
    if not {step.seat.value for step in plan.steps} <= set(_FIXTURE_OPERATIONS):
        return None
    rotation, translation = transform
    seats = fixture_targets(obs)
    if seats is None:
        return None
    assignments = []
    finished = {(a.source_class, a.seat_name, a.target_pose) for a in completed}
    for index, step in enumerate(plan.steps):
        seat = step.seat.value
        name, kind, key = _FIXTURE_OPERATIONS[seat]
        # Other source sizes, supports and qualifiers belong to the generic planner.
        if (
            step.part.value != kind
            or step.legacy_skill is None
            or not _selectors_match(
                step.source_clause, name, (seat, SEATS[seat], "inserted", None)
            )
        ):
            return None
        if (name, seat, "inserted") in finished:
            continue
        observed = locate_part(obs, kind)
        if observed is None:
            return None
        source = rotation.T @ (np.r_[observed["xy"], TABLE_Z] - translation)
        measured_seat = rotation.T @ (np.r_[seats[key], seats["top_z"]] - translation)
        if (
            not np.isfinite(source).all()
            or np.linalg.norm(measured_seat - SEATS[seat]) > 0.018
        ):
            return None
        if (
            name in current
            and np.linalg.norm(current[name].xyz[:2] - source[:2]) > 0.045
        ):
            return None
        assignments.append(
            Assignment(
                name,
                tuple(source),
                seat,
                tuple(measured_seat),
                "inserted",
                0.65,
                index,
                evidence="locked_rgb",
                instruction_clause=step.source_clause,
            )
        )
    return (
        FixtureSequence(assignments, command, transform, completed=completed)
        if assignments
        else None
    )


def tray_sequence(obs, command, transform, current, *, completed=()):
    """Ground one supported tray operation with its frozen RGB perceptors."""
    from fixture.intent import route_instruction
    from kinematics import TABLE_Z
    from parameters import load_parameters
    from tray import detect_tray
    from vision import decode, side_target

    from .generic_skills import BOLTS, TRAY_INNER
    from .goal_assignment import Assignment, _selectors_match

    plan = route_instruction(obs["instruction"])
    if not plan.ok or plan.decoys or len(plan.steps) != 1:
        return None
    step = plan.steps[0]
    if step.seat.value != "tray" or step.legacy_skill is None:
        return None
    name = {"bolt": "bolt_m30x100", "washer": "washer_m33"}.get(step.part.value)
    if name is None or not _selectors_match(
        step.source_clause, name, ("tray", (), "any", None)
    ):
        return None
    if any(a.source_class == name and a.seat_name == "tray" for a in completed):
        return None
    before, after = decode(obs["images"]["right"]), decode(obs["goal"]["right"])
    parameters = load_parameters()
    target = detect_tray(
        before,
        after,
        goal_wrist=decode(obs["goal"]["wrist"]),
        goal_arm_q=parameters.goal_arm_q,
    )
    if target is None:
        return None
    if name == "washer_m33":
        from washer import side_washer
        from washer_rim import side_prior

        source, _ = side_prior(before, after, side_washer)
        height = 0.0025
    else:
        from bolt_transport.pose import estimate

        pose = estimate(obs)
        source = pose["body_xy"] if pose is not None else side_target(before, after)
        height = BOLTS[name][3]
    if source is None or not np.isfinite(source).all():
        return None
    rotation, translation = transform
    source = rotation.T @ (np.r_[source, TABLE_Z + height] - translation)
    seat = rotation.T @ (np.r_[target[0], TABLE_Z + 0.004] - translation)
    if not np.all(seat[:2] >= TRAY_INNER[0]) or not np.all(seat[:2] <= TRAY_INNER[1]):
        return None
    if name in current and np.linalg.norm(current[name].xyz[:2] - source[:2]) > 0.045:
        return None
    assignment = Assignment(
        name,
        tuple(source),
        "tray",
        tuple(seat),
        "any",
        0.65,
        0,
        evidence="locked_rgb",
        instruction_clause=step.source_clause,
    )
    return FixtureSequence((assignment,), command, transform, completed=completed)


class FixtureSequence:
    """Hand an independent operation its predecessor's commanded joints on the next call."""

    needs_fresh_views = False
    needs_wrist_view = False
    locked_motion = True

    def __init__(self, assignments, command, transform, *, completed=()):
        self.assignments = tuple(assignments)
        self.protect_completed_pocket = any(a.seat_name == "hex_m30" for a in completed)
        self.command = command.copy()
        self.transform = transform
        self.index = 0
        self.leaf = None
        self.grip = 1.0
        self.done = self.failed = False
        self.reason = None

    @property
    def assignment(self):
        return self.assignments[self.index]

    @property
    def stage(self):
        return self.leaf.stage if self.leaf else "observe"

    def sync_command(self, command):
        self.command = command.copy()
        # The leaf already accumulated its own nominal target. Replacing it
        # each tick introduces floating-point drift from the archived motion.
        if self.leaf is not None:
            previous = self.leaf.primitive.command
            if not np.allclose(previous, command, rtol=0, atol=1e-12):
                self.leaf.sync_command(command)

    def act(self, obs, views, transform, act_seconds):
        if self.leaf is not None and self.leaf.done:
            self.index += 1
            self.leaf = None
        if self.leaf is None:
            protect = self.protect_completed_pocket or (
                self.index > 0
                and self.assignments[self.index - 1].seat_name == "hex_m30"
            )
            self.leaf = locked_skill(
                self.assignment, self.command, obs, self.transform, protect
            )
            self.leaf.retry = self.retry
        response = self.leaf.act(obs, views, transform, act_seconds)
        self.grip = self.leaf.grip
        self.failed, self.reason = self.leaf.failed, self.leaf.reason
        self.done = self.leaf.done and self.index == len(self.assignments) - 1
        return response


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
        update_needed = primitive.failed or (
            operation == "bore" and primitive.observe_part(obs) is None
        )
        if update_needed:
            placement = _ground_archived_fixture(assignment, obs, transform, operation)
            if placement is not None:
                from fastener_goals.policy import GroundedBolt, GroundedNut

                primitive = (
                    GroundedBolt(protect_pocket=protect_pocket)
                    if operation == "bore"
                    else GroundedNut()
                )
                primitive.reset_constraint(obs, command, placement)
                advance = primitive.act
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
        self.motion_marker = None
        self.responses = {}
        self.skipped_waypoints = 0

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

    def _stalled_motion(self, obs, act_seconds):
        """Retry once only after a motion phase stops making measured progress."""
        moving = {
            "approach",
            "descend",
            "lift",
            "orient",
            "pivot",
            "align",
            "insert",
            "transfer",
            "lower",
            "high",
            "extract",
            "carry_out",
            "head_approach",
            "head_descend",
            "retreat",
        }
        joints = np.asarray(obs["proprio"].get("joint_pos", ()), dtype=float)
        if (
            self.stage not in moving
            or joints.shape != (6,)
            or not np.isfinite(joints).all()
        ):
            self.motion_marker = None
            return None
        step = obs["step"]
        marker = self.motion_marker
        if marker is None or marker[0] != self.stage:
            self.motion_marker = (self.stage, step, step, joints.copy())
            return None
        stage, entered, progressed, previous = marker
        if np.linalg.norm(joints - previous) >= 0.01:
            self.motion_marker = (stage, entered, step, joints.copy())
            return None
        if step - entered < 96 or step - progressed < 64:
            return None
        if getattr(self.retry, "locked_waypoint_used", False) or not self.retry.request(
            step, act_seconds
        ):
            self.failed = True
            self.reason = "locked_waypoint_stalled:" + stage
            return self._hold()
        from .safety import guard

        # Unload a lagging target toward the measured reachable pose. The normal
        # guard checks every recovery increment and preserves the current grip.
        command = self.primitive.command.copy()
        actions = []
        for _ in range(4):
            change = np.clip(0.5 * (joints - command), -0.012, 0.012)
            command += change
            actions.append(
                {"type": "joint_delta", "values": change.tolist(), "gripper": self.grip}
            )
        response, _, _ = guard(
            {"type": "action_chunk", "actions": actions}, self.primitive.command
        )
        self.retry.locked_waypoint_used = True
        self.motion_marker = (stage, step, step, joints.copy())
        for timer in ("stage_step", "start"):
            if hasattr(self.primitive, timer):
                setattr(self.primitive, timer, step + len(actions))
        self.reason = "locked_waypoint_recenter_retry:" + stage
        return response

    def act(self, obs, views, transform, act_seconds):
        step = obs["step"]
        if step not in self.responses:
            self.responses[step] = self._advance(obs, views, transform, act_seconds)
        return self.responses[step]

    def _skip_settled_bore_waypoint(self, obs):
        """Skip only a waypoint already inside the archived position/rotation tolerances."""
        if self.operation != "bore" or self.stage not in {
            "approach",
            "orient",
            "pivot",
            "align",
        }:
            return
        from fixture.bolt import pitched
        from kinematics import TABLE_Z, arm

        state = obs["proprio"]
        joints = np.asarray(state.get("joint_pos", ()), dtype=float)
        position = np.asarray(state.get("ee_pos", ()), dtype=float)
        if (
            joints.shape != (6,)
            or position.shape != (3,)
            or not hasattr(self.primitive, "advance")
        ):
            return
        if self.stage == "approach":
            if self.primitive.target is None or not hasattr(self.primitive, "heading"):
                return
            heading = self.primitive.heading
            axis = np.array([np.cos(heading), np.sin(heading)])
            goal = np.r_[self.primitive.target + 0.018 * axis, TABLE_Z + 0.235]
            rotation = pitched(heading, 0.0)
            after = "descend"
        else:
            if self.primitive.hole is None or not hasattr(self.primitive, "top"):
                return
            rotation = pitched(np.pi / 2, np.pi / 2 - 0.12)
            goal = np.r_[
                self.primitive.hole, self.primitive.top + 0.033
            ] - rotation @ np.array([-0.048, 0.0, 0.133])
            after = "insert"
        actual_rotation = arm(joints)[1]
        cosine = np.clip((np.trace(rotation @ actual_rotation.T) - 1) / 2, -1.0, 1.0)
        if np.linalg.norm(position - goal) < 0.006 and np.arccos(cosine) < 0.12:
            self.primitive.advance(after, obs["step"])
            self.motion_marker = None
            self.skipped_waypoints += 1

    def _advance(self, obs, _views, _transform, act_seconds):
        recovery = self._stalled_motion(obs, act_seconds)
        if recovery is not None:
            return recovery
        self.reason = None
        self._skip_settled_bore_waypoint(obs)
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
