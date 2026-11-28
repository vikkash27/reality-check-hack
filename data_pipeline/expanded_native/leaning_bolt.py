"""Physical teacher for matching-bore insertion from a fixture-supported leaning bolt."""

import math
import sys

import numpy as np

from data_pipeline.expanded_native.mixed import BoreTeacher, point_phase
from data_pipeline.sim.fixture_bolt_teacher import UP, basis, unit
from data_pipeline.sim.seeds import check_seed
from data_pipeline.sim.teacher import Phase, UnsupportedScene

SEEDS = range(21860800, 21860840)
BOLTS = {16: "bolt_m16x50", 24: "bolt_m24x70"}


def size_for(seed):
    if seed not in SEEDS:
        raise ValueError(f"Outside the leaning-bolt training reservation: {seed}")
    check_seed(seed)
    return (16, 24)[(seed - SEEDS.start) // 2 % 2]


def task_spec(seed):
    size = size_for(seed)
    seat = f"bore_m{size}"
    return {
        "task_id": "expanded_leaning_bolt",
        "visibility": "public",
        "instruction": f"Insert the M{size} bolt into its matching round bore. Leave the nut and washer in place.",
        "parts": [
            {
                "id": "bolt",
                "part": BOLTS[size],
                "spawn": {"xy": [0.72, -0.25], "pose": "leaning"},
            },
            {
                "id": "nut",
                "part": "nut_m30",
                "spawn": {
                    "xy": [0.54, -0.27],
                    "jitter": [0.015, 0.015],
                    "yaw_jitter_deg": 60,
                },
            },
            {
                "id": "washer",
                "part": "washer_m33",
                "spawn": {
                    "xy": [0.87, -0.11],
                    "jitter": [0.015, 0.015],
                    "yaw_jitter_deg": 60,
                },
            },
        ],
        "goals": [{"part": "bolt", "seat": seat}],
        "decoys": [{"part": part, "not_in": [seat]} for part in ("washer", "nut")],
    }


class LeaningBoreTeacher(BoreTeacher):
    """Approach from the open side, with the closing pads parallel to the wall."""

    require_release_witness = True
    retained_grasp_phases = ("lift", "orient", "standoff", "align_release", "settle")

    def _set_tip_goal(self, above):
        if self.part.part.part_id != BOLTS[16]:
            return super()._set_tip_goal(above)
        # Approach the inner M16 bore diagonally; a radial wrist runs the
        # elbow into its joint limit while the held bolt turns head-up.
        points = self.env.bolt_points(self.part.name)
        palm, wrist = self._palm_pose()
        axis = wrist.T @ points["axis"]
        offset = wrist.T @ (points["tip"] - palm)
        yaw = math.radians(-40)
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        rotation = basis(UP, heading) @ basis(axis, np.array([0.0, 0.0, 1.0])).T
        target = np.r_[self.seat.xy, self.seat.top_z + above]
        return target - rotation @ offset, rotation, offset, axis

    def _plan(self):
        phases = super()._plan()
        pts = self.env.bolt_points(self.part.name)
        if not -0.90 < pts["axis"][2] < -0.25:
            raise UnsupportedScene(
                "reset or reacquisition does not have a measured leaning bolt"
            )
        inward = unit(np.r_[(-pts["axis"])[:2], 0.0])
        angle = math.radians(72)
        forward = math.sin(angle) * inward - math.cos(angle) * UP
        across = math.cos(angle) * inward + math.sin(angle) * UP
        if across @ self.site_pose(self.q_target)[1][:, 0] < 0:
            across = -across
        rotation = np.column_stack([across, np.cross(forward, across), forward])
        grasp = pts["under_head"] + 0.43 * (pts["tip"] - pts["under_head"])
        palm = grasp - (self.pad_offset + 0.020) * forward
        approach = palm - 0.12 * forward
        if self.part.part.part_id == BOLTS[16]:
            # At the near end of the block, a long lateral approach can pass
            # the right workspace plane. Stage above the grasp instead.
            approach = palm + 0.125 * UP
            self.release_height = -0.005
        return [
            point_phase("approach", 1, approach, rotation, 0.007),
            point_phase("descend", 1, palm, rotation, 0.002),
            Phase("close", 0, wait=30),
            point_phase(
                "test_lift", 0, palm + 0.090 * UP - 0.030 * inward, rotation, 0.003
            ),
            point_phase("lift", 0, palm + 0.29 * UP - 0.070 * inward, rotation, 0.004),
            *phases[5:],
        ]


TEACHER = {"bolt": LeaningBoreTeacher}


def plan(seed):
    spec = task_spec(seed)
    goal = spec["goals"][0]
    fork = (goal["part"], goal["seat"], spec["instruction"], "bolt_bore")
    return spec["parts"], [fork], "workshop"


def environment(eng, seed, fork, *, render=False):
    from rc_engine.tasks.tabletop import TableTask

    spec = task_spec(seed)
    if fork != plan(seed)[1][0]:
        raise ValueError("Unexpected leaning-bolt instruction fork")
    env = eng.TabletopEnv(TableTask.from_json(spec))
    if not env.enforce_safety_stop:
        env.close()
        raise ValueError("Leaning-bolt collection requires enforced native safety")
    env.render = render
    env.configure_episode("three_view", 1200, None)
    return env


def collect_shard(args, output):
    from data_pipeline.expanded_native.collect import collect_mixed
    from data_pipeline.sim import engine

    return collect_mixed(
        engine.load(),
        output,
        args.seeds,
        curriculum=sys.modules[__name__],
        prefix="leaning-bolt",
    )
