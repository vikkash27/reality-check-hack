"""Physically execute washer-first, bolt-through-washer training on mixed native scenes."""

from itertools import groupby

import numpy as np

from data_pipeline.sim import fixture_composition
from data_pipeline.sim.fixture_bolt_teacher import UP, basis

from . import assembly, thin_washer

SOURCE_MODULES = (assembly, fixture_composition, thin_washer)
TRAIN = range(21860900, 21860940)
BALANCED_START = 21860916


def size_for(seed):
    if seed not in TRAIN:
        raise ValueError("Outside the ordered training reservation")
    return 24 if seed < BALANCED_START else (16, 24, 30)[(seed - BALANCED_START) % 3]


class HandoffRingTeacher(assembly.SequenceRingTeacher):
    """Hand the open gripper to the second approach after the washer has settled."""

    def _plan(self):
        # The bolt approach already withdraws the fingers. Its handoff is gated
        # by six consecutive native released, at-rest washer placement steps.
        return [phase for phase in super()._plan() if phase.name != "retreat"]


class ThinHandoffRingTeacher(thin_washer.ThinWasherTeacher):
    """Use the small ring's measured grasp and preserve the same release gate."""

    def _plan(self):
        return [phase for phase in super()._plan() if phase.name != "retreat"]


class TangentBoreTeacher(assembly.GuidedBoreTeacher):
    """Keep the horizontal wrist beside the fixture during measured axial insertion."""

    def __init__(self, env, mj, attempt=0):
        super().__init__(env, mj, attempt)
        # The long, heavy M30 shank displaces the washer when released at 12 mm
        # engagement. Guide half its measured shank length into the bore. The
        # short M16 needs 26%, leaving room for the fingers above its washer.
        fraction = {"bolt_m16x50": 0.26, "bolt_m30x100": 0.50}.get(
            self.part.part.part_id
        )
        if fraction is not None:
            bore_depth = self.seat.top_z - self.seat.floor_z
            self.release_height = -min(
                self.part.part.length * fraction, bore_depth - 0.002
            )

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
    washer = env.task.part("washer").part.part_id
    ring_teacher = (
        ThinHandoffRingTeacher if washer in thin_washer.GRASP else HandoffRingTeacher
    )
    meta, journal = assembly.sequence_rollout(
        eng,
        env,
        seed,
        room,
        ring_teacher=ring_teacher,
        bolt_teacher=TangentBoreTeacher,
        record_geometry=True,
    )
    if meta["accepted"]:
        meta["transport_grasp"] = transport_grasp(meta, journal)
        for stage, evidence in meta["transport_grasp"].items():
            if not evidence["accepted"]:
                meta["accepted"] = False
                meta["rejection"] = f"{stage}_lost_bilateral_grasp_before_release"
                break
        release = meta["release_geometry"]["bolt"]
        if meta["accepted"] and release["height_above_fixture_m"] >= 0:
            meta["accepted"] = False
            meta["rejection"] = "bolt_not_held_inside_bore_before_release"
    return meta, journal


def transport_grasp(meta, journal):
    """Audit both grasp intervals from the verified test lift to the first open command."""
    records = {}
    phases = journal["phase"]
    for column, stage in enumerate(("washer", "bolt")):
        release = meta["release_geometry"][stage]
        stop = release["step"]
        lifts = np.flatnonzero(phases == f"{stage}.lift")
        if not lifts.size or not 0 < stop < len(phases) or lifts[0] >= stop:
            raise ValueError(f"Invalid {stage} lift/release span")
        start = int(lifts[0])
        flags = journal["bilateral"][start:stop, column]
        longest_gap = max(
            (sum(1 for _ in rows) for contact, rows in groupby(flags) if not contact),
            default=0,
        )
        # Each journal entry records contact *after* its action. Index stop-1
        # is independently compared to the teacher's pre-open observation.
        held_at_open = bool(flags[-1] and release["bilateral_before_open"])
        grip = journal["action"][start : stop + 1, 6]
        explicit_open = bool(
            phases[stop] == f"{stage}.release"
            and np.all(grip[:-1] == grip[0])
            and grip[0] < grip[-1] == 1.0
        )
        records[stage] = {
            "first_transport_step": start,
            "release_step": stop,
            "transport_steps": len(flags),
            "bilateral_steps": int(np.sum(flags)),
            "maximum_consecutive_missed_contacts": longest_gap,
            "held_at_open": held_at_open,
            "explicit_open": explicit_open,
            "accepted": held_at_open and explicit_open and longest_gap <= 2,
        }
    return records


def collect_shard(args, output):
    cases = [(seed, size_for(seed), "washer_then_bolt") for seed in args.seeds]
    return assembly.collect_cases(output, cases, run_sequence=sequence_rollout)
