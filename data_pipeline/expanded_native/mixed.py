"""Team-authored training forks on the unmodified participant arm, parts and fixture."""

from __future__ import annotations

import math
from itertools import permutations

import numpy as np

from data_pipeline.sim.fixture_bolt_teacher import UP, FixtureBoltTeacher, unit
from data_pipeline.sim.nut_teacher import NutToPocketTeacher, yaw
from data_pipeline.sim.teacher import (
    BoltToTrayTeacher,
    Phase,
    frame_from_x,
    quat_to_mat,
)

TRAIN = range(21860400, 21860464)
RECOVERY_EXERCISES = range(21860458, 21860464)
STANDING_TRAY = range(21860455, 21860458)
RESERVED_COMBINATIONS = range(21860600, 21860624)
HELD_OUT_GOALS = (
    ("nut_m36", "on_edge", "nut_pocket"),
    ("bolt_m30x100", "leaning", "bolt_bore"),
)
ROOMS = ("office", "workshop", "industrial_bay", "real_cell")
PARTS = ("nut", "bolt", "washer")
# Public instruction forks all use the identical bodies, spawn and room.
SPOTS = ((0.55, -0.25), (0.72, -0.28), (0.86, -0.14))
SPOT_ORDERS = tuple(permutations(SPOTS))
BOLT_SIZES = {16: "m16x50", 24: "m24x70", 30: "m30x100"}


def plan(seed):
    index = seed - TRAIN.start
    if seed not in TRAIN:
        raise ValueError(f"Seed outside mixed training reservation: {seed}")
    block = index // len(SPOT_ORDERS)
    nut = (24, 30, 36)[(index + block) % 3]
    bolt = (16, 24, 30)[(index // 3 + block // 2) % 3]
    washer = (
        33 if seed in RECOVERY_EXERCISES else (33, 20, 16)[(index // 4 + block) % 3]
    )
    # The first six parents cover all source permutations with approachable starts.
    # Later parents vary requested posture independently of the source permutation.
    bolt_pose = (
        "lying" if index < 6 else ("standing", "lying", "leaning")[index // 2 % 3]
    )
    nut_pose = "on_edge" if index >= 6 and index % 4 == 1 and nut != 36 else "lying"
    if seed in STANDING_TRAY or (bolt == 30 and bolt_pose == "leaning"):
        bolt_pose = "standing"
    description = [
        (f"nut_m{nut}", nut_pose, -5),
        (f"bolt_{BOLT_SIZES[bolt]}", bolt_pose, 3),
        (f"washer_m{washer}", "lying", 15),
    ]
    parts = [
        {
            "id": name,
            "part": asset,
            "spawn": {
                "xy": list(xy),
                "jitter": [0.012, 0.014],
                "yaw_deg": yaw,
                "yaw_jitter_deg": 30,
                "pose": pose,
            },
        }
        for name, (asset, pose, yaw), xy in zip(
            PARTS, description, SPOT_ORDERS[index % 6]
        )
    ]
    forks = [
        (
            "nut",
            f"hex_m{nut}",
            f"Seat the M{nut} nut in its matching hex pocket.",
            "nut_pocket",
        ),
        (
            "bolt",
            f"bore_m{bolt}",
            f"Insert the M{bolt} bolt into its matching round hole.",
            "bolt_bore",
        ),
        ("washer", "tray", f"Place the M{washer} washer in the tray.", "washer_tray"),
    ]
    if seed in STANDING_TRAY:
        forks.append(
            (
                "bolt",
                "tray",
                f"Move the M{bolt} bolt to the tray and stand it on its head.",
                "bolt_tray_standing",
            )
        )
    # Only the stock M33 is wide enough to bridge the M24 hole and its chamfer.
    if washer == 33:
        forks.append(
            (
                "washer",
                "bore_m24",
                "Centre the M33 washer flat over the M24 round hole.",
                "washer_bore",
            )
        )
    room = ROOMS[(index + index // 6) % len(ROOMS)]
    return parts, forks, room


def environment(eng, seed, fork, *, render=False):
    from rc_engine.tasks.tabletop import TableTask

    parts, _, _ = plan(seed)
    target, seat, instruction, family = fork
    goal = {"part": target, "seat": seat}
    if family == "bolt_tray_standing":
        goal["pose"] = "standing"
    spec = {
        "task_id": "expanded_native_mixed",
        "visibility": "public",
        "instruction": instruction,
        "parts": parts,
        "goals": [goal],
        "decoys": [
            {"part": part, "not_in": [seat]} for part in PARTS if part != target
        ],
    }
    env = eng.TabletopEnv(TableTask.from_json(spec))
    if not env.enforce_safety_stop:
        env.close()
        raise ValueError("The demonstration collector requires enforced force safety")
    env.render = render
    env.configure_episode("three_view", 1200, None)
    return env


def position(xy, height):
    return np.array([*xy[:2], height])


def point_phase(name, grip, point, rot, speed, wait=20):
    return Phase(name, grip, point, rot, speed, wait)


class RingTeacher(BoltToTrayTeacher):
    """Pinch a flat ring on opposite sides and centre its measured bore before release."""

    def __init__(self, env, mj, attempt=0, exercise_recovery=False):
        self.attempt = attempt
        self.exercise_recovery = exercise_recovery
        super().__init__(env, mj)

    def _plan(self):
        goal = self.env.task.goals[0]
        self.part = self.env.task.part(goal.part)
        self.seat = self.env.seats[goal.seat]
        start, _ = self.env.part_pose(self.part.name)
        heading = float(math.atan2(start[1], start[0]))
        if self.attempt and not self.exercise_recovery:
            heading += math.pi / 3
        rot = frame_from_x([math.cos(heading), math.sin(heading)])
        palm = position(start, self.reach + 0.0005)
        # In recovery exercises the first closure is intentionally missed.
        # The actual open-gripper approach and lift stay in the raw journal.
        close_grip = 1.0 if self.exercise_recovery and not self.attempt else 0.0
        return [
            point_phase("approach", 1, palm + 0.13 * UP, rot, 0.010),
            point_phase("descend", 1, palm, rot, 0.003),
            Phase("close", close_grip, wait=24),
            point_phase("test_lift", close_grip, palm + 0.065 * UP, rot, 0.003, 14),
            point_phase("lift", 0, palm + 0.18 * UP, rot, 0.006),
            Phase("transfer", 0),
            Phase("align_release", 0),
            Phase("release", 1, wait=25),
            Phase("retreat", 1),
            Phase("hold", 1, wait=10**9),
        ]

    def _begin_phase(self, control_step):
        ph = self.phase
        palm = self.env.data.site_xpos[self.env.tip].copy()
        rot = self.env.data.site_xmat[self.env.tip].reshape(3, 3).copy()
        if ph.name in ("transfer", "align_release"):
            source, _ = self.env.part_pose(self.part.name)
            clearance = 0.12 if ph.name == "transfer" else 0.005
            # On a tray the skirt must clear the lip. Over a bore the ring
            # stays level and is released 5 mm above the seat's top face.
            z = self.seat.top_z + self.part.part.thickness / 2 + clearance
            ph.pos = position(self.seat.xy, z) + (palm - source)
            ph.rot, ph.wait = rot, 30
            ph.speed = 0.006 if ph.name == "transfer" else 0.002
        elif ph.name == "retreat":
            ph.pos, ph.rot = palm + 0.10 * UP, rot
            ph.speed, ph.wait = 0.004, 15
        super()._begin_phase(control_step)

    def _on_phase_end(self):
        pass


class PocketTeacher(NutToPocketTeacher):
    """Reuse the scorer-verified flat nut primitive with named target selection."""

    def __init__(self, env, mj, attempt=0):
        self.attempt = attempt
        super().__init__(env, mj)

    def _plan(self):
        self.part = self.env.task.part(self.env.task.goals[0].part)
        nut, rotation = self.env.part_pose(self.part.name)
        if abs(rotation[2, 2]) < 0.9:
            return self._tip_to_flat(nut, rotation)
        return self._flat_pick()

    def _tip_to_flat(self, nut, rotation):
        # Pick the exposed upper rim across the thickness, turn it flat while
        # held, then release above the table before planning a flat pickup.
        axis = unit(rotation[:2, 2])
        tangent = np.array([-axis[1], axis[0]])
        if tangent @ self.site_pose(self.q_target)[1][:2, 0] < 0:
            tangent = -tangent
        wrist = frame_from_x(tangent)
        palm = position(nut, float(nut[2]) + 0.011 + self.pad_offset + 0.024)
        self.edge_start = nut.copy()
        return [
            point_phase("edge_approach", 1, palm + 0.110 * UP, wrist, 0.008),
            point_phase("edge_descend", 1, palm, wrist, 0.003),
            Phase("edge_close", 0, wait=26),
            point_phase("edge_test_lift", 0, palm + 0.072 * UP, wrist, 0.003),
            point_phase("edge_lift", 0, palm + 0.177 * UP, wrist, 0.006),
            Phase("edge_rotate", 0),
            Phase("edge_lower", 0),
            Phase("edge_open", 1, wait=26),
            Phase("edge_retreat", 1),
            Phase("edge_wait", 1, wait=20),
            Phase("hold", 1, wait=10**9),
        ]

    def _begin_phase(self, control_step):
        ph = self.phase
        if ph.name in ("edge_rotate", "edge_lower", "edge_retreat"):
            palm = self.env.data.site_xpos[self.env.tip].copy()
            wrist = self.env.data.site_xmat[self.env.tip].reshape(3, 3).copy()
            source, rotation = self.env.part_pose(self.part.name)
            if ph.name == "edge_rotate" and source[2] >= self.edge_start[2] + 0.025:
                axis = rotation[:, 2]
                if axis[2] < 0:
                    axis = -axis
                turn = np.cross(axis, UP)
                cosine = axis @ UP
                x, y, z = turn
                cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
                change = np.eye(3) + cross + cross @ cross / (1.0 + cosine)
                ph.rot = change @ wrist
                ph.pos = position(self.edge_start, 0.185) + change @ (palm - source)
            elif ph.name == "edge_lower":
                ph.pos, ph.rot = (
                    position(self.edge_start, 0.052) + (palm - source),
                    wrist,
                )
            else:
                ph.pos, ph.rot = palm + 0.10 * UP, wrist
            ph.speed, ph.wait = 0.003, 20
        if ph.name == "lower" and hasattr(self, "edge_start"):
            # The repeated grasp has a fresh physical offset. Keep the closed
            # fingertips above the lip and let gravity seat the aligned nut.
            palm = self.env.data.site_xpos[self.env.tip].copy()
            wrist = self.env.data.site_xmat[self.env.tip].reshape(3, 3).copy()
            source, rotation = self.env.part_pose(self.part.name)
            goal = self.env.task.goals[0]
            target, quaternion = self.env.seated_pose(goal)
            symmetry = math.pi / 3
            angle = (
                yaw(quat_to_mat(quaternion)) - yaw(rotation) + symmetry / 2
            ) % symmetry - symmetry / 2
            cosine, sine = math.cos(angle), math.sin(angle)
            change = np.array(
                [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
            )
            ph.rot = change @ wrist
            ph.pos = target + 0.025 * UP + change @ (palm - source)
            ph.pos[2] = max(
                ph.pos[2], self.env.seats[goal.seat].top_z + self.reach + 0.02
            )
        super()._begin_phase(control_step)

    def _flat_pick(self):
        phases = super()._plan()
        approach, descend, close, lift, *tail = phases
        if self.attempt:
            # Change the physical grasp to the next equivalent pair of flats.
            angle = math.pi / 3
            for phase in (
                approach,
                descend,
                lift,
                *(p for p in tail if p.rot is not None),
            ):
                yaw = math.atan2(phase.rot[1, 0], phase.rot[0, 0]) + angle
                phase.rot = frame_from_x([math.cos(yaw), math.sin(yaw)])
        test_lift = point_phase(
            "test_lift", 0, descend.pos + 0.065 * UP, descend.rot, 0.003
        )
        return [approach, descend, close, test_lift, lift, *tail]

    def _on_phase_end(self):
        if self.phase.name == "edge_wait":
            _, rotation = self.env.part_pose(self.part.name)
            if abs(rotation[2, 2]) >= 0.9:
                self.phases[self.state.phase_index + 1 :] = self._flat_pick()
        super()._on_phase_end()


class BoreTeacher(FixtureBoltTeacher):
    """Extend the bore teacher to a selected bolt, including head-down starts."""

    def __init__(self, env, mj, attempt=0):
        self.attempt = attempt
        super().__init__(env, mj, grasp_fraction=0.32, release_height=0.018)

    def _plan(self):
        self.goal = self.env.task.goals[0]
        self.part = self.env.task.part(self.goal.part)
        self.seat = self.env.seats[self.goal.seat]
        pts = self.env.bolt_points(self.part.name)
        self.plan_info = {}
        # Pinch near the top of a standing shank, or near the head of a lying one.
        if abs(pts["axis"][2]) >= 0.25:
            fraction = 0.68 if not self.attempt else 0.53
            tangent = np.asarray([-pts["centre"][1], pts["centre"][0]])
        else:
            fraction = 0.29 if not self.attempt else 0.48
            tangent = pts["axis"][:2].copy()
        grasp = pts["under_head"] + fraction * (pts["tip"] - pts["under_head"])
        if tangent @ self.site_pose(self.q_target)[1][:2, 0] < 0:
            tangent = -tangent
        rotation = frame_from_x(unit(tangent))
        palm = position(grasp, max(self.reach + 0.002, grasp[2] + self.pad_offset))
        return [
            point_phase("approach", 1, palm + 0.14 * UP, rotation, 0.010),
            point_phase("descend", 1, palm, rotation, 0.003),
            Phase("close", 0, wait=24),
            point_phase("test_lift", 0, palm + 0.065 * UP, rotation, 0.003),
            point_phase("lift", 0, palm + 0.27 * UP, rotation, 0.005),
            Phase("orient", 0),
            Phase("standoff", 0),
            Phase("align_release", 0),
            Phase("settle", 0, wait=10),
            Phase("release", 1, wait=24),
            Phase("retreat", 1),
            Phase("hold", 1, wait=10**9),
        ]


class StandingTrayTeacher(BoreTeacher):
    """Preserve the upright bolt pose through a tray transfer and release."""

    def _plan(self):
        phases = super()._plan()
        return [
            *phases[:5],
            Phase("standing_transfer", 0),
            Phase("standing_lower", 0),
            Phase("release", 1, wait=24),
            Phase("retreat", 1),
            Phase("hold", 1, wait=10**9),
        ]

    def _begin_phase(self, control_step):
        ph = self.phase
        if ph.name in ("standing_transfer", "standing_lower"):
            source, rotation = self.env.part_pose(self.part.name)
            palm, wrist = self._palm_pose()
            destination, _ = self.env.seated_pose(self.goal)
            if rotation[2, 0] > -0.9:
                ph.pos, ph.rot = palm, wrist
            else:
                clearance = 0.16 if ph.name == "standing_transfer" else 0.012
                ph.pos, ph.rot = destination + clearance * UP + (palm - source), wrist
            ph.speed = 0.005 if ph.name == "standing_transfer" else 0.002
            ph.wait = 30
        super()._begin_phase(control_step)


TEACHER = {"nut": PocketTeacher, "bolt": BoreTeacher, "washer": RingTeacher}
