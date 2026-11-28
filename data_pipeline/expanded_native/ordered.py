"""Physically execute washer-first, bolt-through-washer training on mixed native scenes."""

import numpy as np

from data_pipeline.sim import fixture_composition
from data_pipeline.sim.fixture_bolt_teacher import UP, basis

from . import assembly

SOURCE_MODULES = (assembly, fixture_composition)
TRAIN = range(21860900, 21860940)
SIZE = 24


class HandoffRingTeacher(assembly.SequenceRingTeacher):
    """Hand the open gripper to the second approach after the washer has settled."""

    def _plan(self):
        # The bolt approach already withdraws the fingers. Its handoff is gated
        # by six consecutive native released, at-rest washer placement steps.
        return [phase for phase in super()._plan() if phase.name != "retreat"]


class TangentBoreTeacher(assembly.GuidedBoreTeacher):
    """Keep the horizontal wrist beside the fixture during measured axial insertion."""

    def _set_tip_goal(self, above):
        pts = self.env.bolt_points(self.part.name)
        palm, wrist = self._palm_pose()
        axis_local = wrist.T @ pts["axis"]
        tip_local = wrist.T @ (pts["tip"] - palm)
        heading = np.arctan2(self.seat.xy[1], self.seat.xy[0]) + np.pi / 2
        tangent = np.array([np.cos(heading), np.sin(heading), 0.0])
        desired = basis(UP, tangent) @ basis(axis_local, UP).T
        goal = np.r_[self.seat.xy, self.seat.top_z + above]
        return goal - desired @ tip_local, desired, tip_local, axis_local


def sequence_rollout(eng, env, seed, room):
    meta, journal = assembly.sequence_rollout(
        eng,
        env,
        seed,
        room,
        ring_teacher=HandoffRingTeacher,
        bolt_teacher=TangentBoreTeacher,
        record_geometry=True,
    )
    if meta["accepted"]:
        release = meta["release_geometry"]["bolt"]
        if (
            not release["bilateral_before_open"]
            or release["height_above_fixture_m"] >= 0
        ):
            meta["accepted"] = False
            meta["rejection"] = "bolt_not_held_inside_bore_before_release"
    return meta, journal


def collect_shard(args, output):
    if any(seed not in TRAIN for seed in args.seeds):
        raise ValueError("Outside the ordered training reservation")
    cases = [(seed, SIZE, "washer_then_bolt") for seed in args.seeds]
    return assembly.collect_cases(output, cases, run_sequence=sequence_rollout)
