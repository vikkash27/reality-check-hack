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


def fixture_sequence(obs, command, transform, current):
    """Bind two independent observed fasteners before starting their archived motions."""
    from fixture.intent import route_instruction
    from fixture.perception import fixture_targets, locate_part
    from kinematics import TABLE_Z

    from .goal_assignment import SEATS, Assignment, _selectors_match

    plan = route_instruction(obs["instruction"])
    if not plan.ok or plan.decoys or len(plan.steps) != 2:
        return None
    if {step.seat.value for step in plan.steps} != set(_FIXTURE_OPERATIONS):
        return None
    rotation, translation = transform
    seats = fixture_targets(obs)
    if seats is None:
        return None
    assignments = []
    for index, step in enumerate(plan.steps):
        seat = step.seat.value
        name, kind, key = _FIXTURE_OPERATIONS[seat]
        # Other source sizes, supports and qualifiers belong to the generic planner.
        if step.part.value != kind or step.legacy_skill is None or not _selectors_match(
            step.source_clause, name, (seat, SEATS[seat], "inserted", None)
        ):
            return None
        observed = locate_part(obs, kind)
        if observed is None:
            return None
        source = rotation.T @ (np.r_[observed["xy"], TABLE_Z] - translation)
        measured_seat = rotation.T @ (np.r_[seats[key], seats["top_z"]] - translation)
        if not np.isfinite(source).all() or np.linalg.norm(measured_seat - SEATS[seat]) > 0.018:
            return None
        if name in current and np.linalg.norm(current[name].xyz[:2] - source[:2]) > 0.045:
            return None
        assignments.append(Assignment(
            name, tuple(source), seat, tuple(measured_seat), "inserted",
            0.65, index, evidence="locked_rgb", instruction_clause=step.source_clause,
        ))
    return FixtureSequence(assignments, command, transform)


class FixtureSequence:
    """Hand an independent operation its predecessor's commanded joints on the next call."""

    needs_fresh_views = False
    needs_wrist_view = False
    locked_motion = True

    def __init__(self, assignments, command, transform):
        self.assignments = tuple(assignments)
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
            protect = getattr(self, "prior_pocket", False) or (self.index > 0 and self.assignments[self.index - 1].seat_name == "hex_m30")
            if getattr(self, "placements", None):
                from fastener_goals.policy import GroundedBolt, GroundedNut

                placement = self.placements[self.assignment.source_class]
                if placement.kind == "bolt":
                    primitive, operation = GroundedBolt(protect_pocket=protect), "bore"
                else:
                    primitive, operation = GroundedNut(), "pocket"
                primitive.reset_constraint(obs, self.command, placement)
                self.leaf = LockedSkill(primitive, primitive.act, self.assignment, self.transform, operation)
            else:
                self.leaf = locked_skill(self.assignment, self.command, obs, self.transform, protect)
            self.leaf.retry = self.retry
        response = self.leaf.act(obs, views, transform, act_seconds)
        self.grip = self.leaf.grip
        self.failed, self.reason = self.leaf.failed, self.leaf.reason
        self.done = self.leaf.done and self.index == len(self.assignments) - 1
        return response


def _tray_leaf(operation, obs, command):
    if operation == "bolt_tray":
        from bolt_transport.controller import BoltTransport

        primitive = BoltTransport()
        primitive.load()
        advance = primitive.advance
    else:
        from washer import WasherTray

        primitive = WasherTray()
        primitive.load()
        advance = primitive.washer_step
    primitive.command = np.array(command, dtype=float, copy=True)
    primitive.stage = "detect"
    primitive.stage_step = obs["step"]
    primitive.target = None
    primitive.retries = 0
    return primitive, advance


def locked_skill(assignment, command, obs, transform, protect_pocket):
    operation = _OPERATIONS.get(
        (assignment.source_class, assignment.seat_name, assignment.target_pose)
    )
    if operation is None or assignment.support_class is not None:
        return None
    if operation.endswith("_tray"):
        primitive, advance = _tray_leaf(operation, obs, command)
    elif operation == "bore":
        from fixture.bolt_identity import IdentityBoltSkill
        from fixture.clearance import ClearanceBoltSkill

        primitive = ClearanceBoltSkill() if protect_pocket else IdentityBoltSkill()
        advance = primitive.act
    else:
        from fixture.nut import NutSkill

        primitive = NutSkill()
        advance = primitive.act
    if not operation.endswith("_tray"):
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
        if getattr(self, "first_packet", None) is not None:
            response, self.first_packet = self.first_packet, None
        else:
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


def _grounded_sequence(obs, command, transform, completed, expected):
    """Call the archived selector and detailed outline fit on this observation."""
    from fastener_goals.grounding import ground
    from fixture.intent import route_instruction
    from kinematics import TABLE_Z
    from kit_choice import nut_placement
    from kit_choice import request as nut_request
    from spatial_tray import placement as tray_placement
    from spatial_tray import request as spatial_request

    from .generic_skills import BOLTS
    from .goal_assignment import Assignment
    from .safety import target_in_workspace

    instruction = obs["instruction"]
    nearer = spatial_request(instruction)
    selector = nut_request(instruction)
    if nearer is not None:
        placements, _, _ = tray_placement(obs, nearer)
    elif selector:
        placements, _, _ = nut_placement(obs, selector)
    else:
        plan = route_instruction(instruction)
        if not plan.ok:
            return None
        placements, _, _ = ground(plan, obs)
    r, t = transform
    assignments, fits = [], {}
    for placement in placements:
        if placement.part is None or placement.kind not in {"bolt", "nut"}:
            return None
        size = placement.source.size
        if placement.kind == "bolt":
            name = next((n for n in BOLTS if n.startswith(f"bolt_m{size}x")), None)
        else:
            name = f"nut_m{size}"
        if name is None:
            return None
        if name in completed:
            continue
        source = np.r_[placement.part["xy"], TABLE_Z]
        seat = np.r_[placement.target, placement.top]
        if not target_in_workspace(source) or not target_in_workspace(seat):
            return None
        pose = "any" if placement.seat == "tray" else "inserted"
        assignment = Assignment(
            name,
            tuple(r.T @ (source - t)),
            placement.seat,
            tuple(r.T @ (seat - t)),
            pose,
            0.65,
            len(assignments),
            evidence="locked_rgb",
        )
        assignments.append(assignment)
        fits[name] = placement
    if not assignments:
        return None
    if expected is not None and (
        expected.support_class is not None
        or (expected.source_class, expected.seat_name, expected.target_pose)
        != (
            assignments[0].source_class,
            assignments[0].seat_name,
            assignments[0].target_pose,
        )
    ):
        return None
    sequence = FixtureSequence(assignments, command, transform)
    sequence.placements = fits
    sequence.prior_pocket = "nut_m30" in completed
    return sequence, transform


def archived_localize(obs, command, completed=(), expected=None):
    """Bind the 7536371 RGB locators to the current command, including late handoff."""
    from fixture.perception import _fixture, locate_part
    from hybrid.planner import Skill, plan_instruction
    from kinematics import TABLE_Z, rz

    from .goal_assignment import SEATS, Assignment
    from .safety import target_in_workspace

    if "instruction" not in obs or "goal" not in obs or "images" not in obs:
        return None
    route = plan_instruction(obs["instruction"]).skills
    operation = None
    if expected is not None and expected.support_class is None:
        operation = _OPERATIONS.get(
            (expected.source_class, expected.seat_name, expected.target_pose)
        )
    fixture = _fixture(obs["goal"]["wrist"])
    if fixture is None:
        return None
    origin, yaw = fixture
    rotation, translation = rz(yaw), np.r_[origin, TABLE_Z]
    transform = (rotation, translation)
    if not route:
        grounded = _grounded_sequence(obs, command, transform, completed, expected)
        if grounded is not None or operation is None:
            return grounded
    if len(route) == 2:
        sequence = fixture_sequence(obs, command, transform, {})
        if sequence is None:
            return _grounded_sequence(obs, command, transform, completed, expected)
        pending = [a for a in sequence.assignments if a.source_class not in completed]
        if not pending or (
            expected is not None
            and (pending[0].source_class, pending[0].seat_name, pending[0].target_pose)
            != (expected.source_class, expected.seat_name, expected.target_pose)
        ):
            return None
        sequence.assignments = tuple(pending)
        sequence.prior_pocket = "nut_m30" in completed
        return sequence, transform
    if route == (Skill.BOLT_TRAY,):
        name, operation = "bolt_m30x100", "bolt_tray"
    elif route == (Skill.WASHER_TRAY,):
        name, operation = "washer_m33", "washer_tray"
    elif operation is not None:
        name = expected.source_class
    else:
        return None
    if (
        expected is not None
        and operation.endswith("_tray")
        and (
            expected.seat_name != "tray"
            or expected.target_pose != "any"
            or expected.support_class is not None
        )
    ):
        return None
    if name in completed or (expected is not None and expected.source_class != name):
        return None
    if operation in ("bore", "pocket"):
        source = locate_part(obs, "bolt" if operation == "bore" else "nut")
        if source is None or not target_in_workspace(np.r_[source["xy"], TABLE_Z]):
            return None
        seat = "bore_m16" if operation == "bore" else "hex_m30"
        xyz = rotation.T @ (np.r_[source["xy"], TABLE_Z] - translation)
        assignment = Assignment(
            name,
            tuple(xyz),
            seat,
            SEATS[seat],
            "inserted",
            0.65,
            0,
            evidence="locked_rgb",
        )
        return locked_skill(
            assignment, command, obs, transform, "nut_m30" in completed
        ), transform

    # Startup must use the same target/refinement and first chunk as the actual
    # tray leaf. Its command accumulator is initialized to the *live* target.
    primitive, advance = _tray_leaf(operation, obs, command)
    request = (
        dict(obs, instruction="Put the bolt in the tray.")
        if operation == "bolt_tray"
        else obs
    )
    first_packet = advance(request)
    if primitive.stage in ("detect", "missing", "failed") or primitive.target is None:
        return None
    source, seat = np.r_[primitive.target, TABLE_Z], np.r_[primitive.tray, TABLE_Z]
    if not target_in_workspace(source) or not target_in_workspace(seat):
        return None
    assignment = Assignment(
        name,
        tuple(rotation.T @ (source - translation)),
        "tray",
        tuple(rotation.T @ (seat - translation)),
        "any",
        0.65,
        0,
        evidence="locked_rgb",
    )
    skill = LockedSkill(primitive, advance, assignment, transform, operation)
    if not skill._bound_to_scene():
        return None
    skill.first_packet = first_packet
    return skill, transform
