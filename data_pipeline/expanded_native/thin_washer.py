"""Physically pick thin native washers with pre-shaped jaws on mixed-object scenes."""

from __future__ import annotations

import sys
from itertools import permutations

from data_pipeline.sim import engine
from data_pipeline.sim.teacher import UnsupportedScene

from . import mixed

TRAIN = range(21860700, 21860740)
SPOTS = ((0.52, -0.25), (0.72, -0.25), (0.87, -0.07))
ORDERS = tuple(permutations(SPOTS))
# Native 2F-140 calibration. In the near-closed regime the pad ends extend
# ~22 mm farther than at full opening. Leave the 3 mm washer's rim between
# the pads; narrow just enough to maintain friction without tilting/ejecting it.
# Each entry gives approach aperture, contact aperture and absolute palm Z (m).
GRASP = {
    "washer_m16": (0.39, 0.314, 0.13663),
    "washer_m20": (0.44, 0.360, 0.13563),
}


class ThinWasherTeacher(mixed.RingTeacher):
    """Pre-shape above the worktop, then carry the ring level to an explicit release."""

    require_release_witness = True

    def _plan(self):
        phases = super()._plan()
        size = self.part.part.part_id
        if size not in GRASP or abs(self.env.part_pose(self.part.name)[1][2, 2]) < 0.90:
            raise UnsupportedScene("Thin washer must rest flat on the table")
        preshape, pinch, palm_z = GRASP[size]
        descend = next(phase for phase in phases if phase.name == "descend")
        correction = palm_z - descend.pos[2]
        for phase in phases:
            if phase.name in ("approach", "descend", "test_lift", "lift"):
                phase.pos[2] += correction
            if phase.name in ("approach", "descend"):
                phase.gripper = preshape
            elif phase.name in (
                "close",
                "test_lift",
                "lift",
                "transfer",
                "align_release",
            ):
                phase.gripper = pinch
        return phases

    def _begin_phase(self, control_step):
        super()._begin_phase(control_step)
        if self.phase.name == "align_release":
            # Keep the pads clear of the tray skirt and chamfer while letting
            # the ring settle under gravity from the explicit open command.
            self.phase.pos[2] += 0.015 if self.seat.kind == "tray" else 0.002


TEACHER = {
    "washer": ThinWasherTeacher,
    "bolt": mixed.BoreTeacher,
    "nut": mixed.PocketTeacher,
}


def plan(seed):
    if seed not in TRAIN:
        raise ValueError(f"Outside the thin washer training reservation: {seed}")
    index = seed - TRAIN.start
    size = (16, 20)[index % 2]
    order = ORDERS[(index // 2) % len(ORDERS)]
    room = ("workshop", "office", "industrial_bay", "real_cell")[(index // 2) % 4]
    nut_size = (24, 30, 36)[(index // 2) % 3]
    bolt_size = (16, 24, 30)[(index // 3) % 3]
    components = (
        ("washer", f"washer_m{size}"),
        ("bolt", f"bolt_{mixed.BOLT_SIZES[bolt_size]}"),
        ("nut", f"nut_m{nut_size}"),
    )
    parts = [
        {
            "id": name,
            "part": asset,
            "spawn": {
                "xy": list(xy),
                "jitter": [0.012, 0.012],
                "yaw_jitter_deg": 50,
                "pose": "lying",
            },
        }
        for (name, asset), xy in zip(components, order, strict=True)
    ]
    forks = [
        ("washer", "tray", f"Place the M{size} washer in the tray.", "washer_tray")
    ]
    if size == 20:
        # The M20's 37 mm outer diameter bridges the M16 chamfer (36 mm).
        # The M16's 30 mm washer cannot span any stock bore.
        forks.append(
            (
                "washer",
                "bore_m16",
                "Centre the M20 washer flat over the smallest round bore.",
                "washer_bore",
            )
        )
    # One additional target from exactly the same start. Alternate by
    # permutation block to decorrelate size/position and requested part.
    if (index // 2) % 2 == 0:
        forks.append(
            (
                "bolt",
                f"bore_m{bolt_size}",
                f"Seat the M{bolt_size} bolt in its matching bore.",
                "bolt_bore",
            )
        )
    else:
        forks.append(
            (
                "nut",
                f"hex_m{nut_size}",
                f"Seat the M{nut_size} nut in its matching hex pocket.",
                "nut_pocket",
            )
        )
    return parts, forks, room


def environment(eng, seed, fork):
    from rc_engine.tasks.tabletop import TableTask

    parts, forks, _ = plan(seed)
    if fork not in forks:
        raise ValueError("Undeclared thin washer fork")
    target, seat, instruction, _ = fork
    task = TableTask.from_json(
        {
            "task_id": "expanded_thin_washer",
            "visibility": "public",
            "instruction": instruction,
            "parts": parts,
            "goals": [{"part": target, "seat": seat}],
            "decoys": [
                {"part": part["id"], "not_in": [seat]}
                for part in parts
                if part["id"] != target
            ],
        }
    )
    env = eng.TabletopEnv(task)
    if not env.enforce_safety_stop:
        env.close()
        raise ValueError("Enforced native protective stop required")
    env.render = False
    env.configure_episode("three_view", 1200, None)
    return env


def collect_shard(args, output):
    from .collect import collect_mixed

    return collect_mixed(
        engine.load(),
        output,
        args.seeds,
        curriculum=sys.modules[__name__],
        prefix="thin-washer",
    )
