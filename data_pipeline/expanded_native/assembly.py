"""Diagnose native washer/bolt assembly fits and passive goal stability.

The probe places goal parts directly before applying open-gripper hold actions.
Its results are physical feasibility diagnostics and never imitation examples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine
from data_pipeline.sim.fixture_composition import TeacherEnvironment
from data_pipeline.sim.replay import wire_action
from data_pipeline.sim.seeds import check_seed
from data_pipeline.sim.teacher import BoltToTrayTeacher, Phase, frame_from_x

from .mixed import BoreTeacher, RingTeacher, point_phase, position

SEED_START = 21860500
SEED_STOP = 21860532
PAIRS = {
    16: ("bolt_m16x50", "washer_m20", "bore_m16"),
    24: ("bolt_m24x70", "washer_m33", "bore_m24"),
    30: ("bolt_m30x100", "washer_m33", "bore_m30"),
}


class AssemblyRingTeacher(RingTeacher):
    """Lower a pinched washer around a standing bolt using measured live poses."""

    def _plan(self):
        self.goal = self.env.task.goals[0]
        if self.goal.seat or not self.goal.on:
            raise ValueError("Expected the native washer-on-standing-bolt goal")
        self.part = self.env.task.part(self.goal.part)
        start, _ = self.env.part_pose(self.part.name)
        self.start_z = float(start[2])
        heading = math.atan2(start[1], start[0]) + self.attempt * math.pi / 3
        rot = frame_from_x([math.cos(heading), math.sin(heading)])
        palm = position(start, self.reach + 0.0005)
        return [
            point_phase("approach", 1, palm + [0, 0, 0.13], rot, 0.010),
            point_phase("descend", 1, palm, rot, 0.003),
            Phase("close", 0, wait=24),
            point_phase("test_lift", 0, palm + [0, 0, 0.065], rot, 0.003, 20),
            point_phase("lift", 0, palm + [0, 0, 0.20], rot, 0.005),
            Phase("transfer", 0),
            Phase("align_release", 0),
            Phase("release", 1, wait=25),
            Phase("retreat", 1),
            Phase("hold", 1, wait=10**9),
        ]

    def _begin_phase(self, control_step):
        phase = self.phase
        palm = self.env.data.site_xpos[self.env.tip].copy()
        rot = self.env.data.site_xmat[self.env.tip].reshape(3, 3).copy()
        if phase.name in ("transfer", "align_release"):
            source, _ = self.env.part_pose(self.part.name)
            points = self.env.bolt_points(self.goal.on)
            above = max(points["tip"][2], points["head"][2]) + 0.050
            finish = points["under_head"][2] + self.part.part.thickness / 2 + 0.005
            target = position(
                points["under_head"], above if phase.name == "transfer" else finish
            )
            phase.pos = target + (palm - source)
            phase.rot, phase.wait = rot, 30
            phase.speed = 0.005 if phase.name == "transfer" else 0.0015
        elif phase.name == "retreat":
            phase.pos, phase.rot = palm + [0, 0, 0.13], rot
            phase.speed, phase.wait = 0.003, 20
        BoltToTrayTeacher._begin_phase(self, control_step)


class SequenceRingTeacher(RingTeacher):
    """Take an explicit test lift before positioning a washer over a bore."""

    def _plan(self):
        phases = super()._plan()
        lift = next(phase for phase in phases if phase.name == "test_lift")
        lift.pos = lift.pos + [0, 0, 0.022]
        return phases


class GuidedBoreTeacher(BoreTeacher):
    """Engage the native bore before release to constrain a falling upright shank."""

    def __init__(self, env, mj, attempt=0):
        super().__init__(env, mj, attempt)
        self.release_height = -0.012


def sequence_rollout(
    eng,
    env,
    seed,
    room,
    *,
    ring_teacher=SequenceRingTeacher,
    bolt_teacher=GuidedBoreTeacher,
    record_geometry=False,
):
    """Execute two checked pick-and-place primitives with native ordered scoring."""
    from data_pipeline.expanded_native.collect import Witness, measured, wire_step

    raw = env.reset(seed, {"profile": "public", "room": room})
    initial_hash = env.state_hash()
    initial = {name: env.part_pose(name)[0].copy() for name in env.part_body}
    poses = {
        name: {"xyz_m": value.tolist(), "rot": env.part_pose(name)[1].tolist()}
        for name, value in initial.items()
    }
    witness = Witness(env)
    requested, actions, states, hashes, phases = [], [], [], [], []
    clamps = Counter()
    test_lift = {"washer": 0.0, "bolt": 0.0}
    pinch = Counter()
    stage = "washer"
    teacher = ring_teacher(env, eng.mujoco)
    test_phase_seen = False
    first_placement = None
    first_hold = 0
    preservation = {"nut": 0.0, "bolt_before_handoff": 0.0, "washer_after_handoff": 0.0}
    rejection = None
    result = None
    releases = {}
    geometry = []
    geometry_fields = ("washer_xyz", "bolt_tip_xyz", "bilateral", "native_goal_met")
    handoff_step = None
    for step in range(1200):
        delta, grip, phase = teacher.act(step)
        if record_geometry and phase == "release" and stage not in releases:
            seat = env.seats[env.task.goals[0].seat]
            point = (
                env.part_pose("washer")[0]
                if stage == "washer"
                else env.bolt_points("bolt")["tip"]
            )
            releases[stage] = {
                "step": step,
                "bilateral_before_open": len(witness.observe(env).get(stage, ())) == 2,
                "reference": "washer_centre" if stage == "washer" else "bolt_tip",
                "height_above_fixture_m": float(point[2] - seat.top_z),
                "lateral_distance_to_bore_m": float(
                    np.linalg.norm(point[:2] - seat.xy)
                ),
            }
        states.append(measured(raw))
        row = np.r_[delta, grip]
        result, applied = wire_step(eng, env, row)
        teacher.observe(env.target)
        raw = result.obs
        requested.append(row)
        actions.append(applied)
        hashes.append(env.state_hash())
        phases.append(stage + "." + phase)
        clamps.update(result.limits["speed_scaled"])
        touching = witness.observe(env)
        if record_geometry:
            geometry.append(
                (
                    env.part_pose("washer")[0],
                    env.bolt_points("bolt")["tip"],
                    [len(touching.get(name, ())) == 2 for name in ("washer", "bolt")],
                    [goal.met for goal in env.last_eval.goals],
                )
            )
        test_phase_seen = test_phase_seen or phase == "test_lift"
        if len(touching.get(stage, ())) == 2:
            pinch[stage] += 1
            if phase == "test_lift":
                test_lift[stage] = max(
                    test_lift[stage],
                    float(env.part_pose(stage)[0][2] - initial[stage][2]),
                )
        preservation["nut"] = max(
            preservation["nut"],
            float(np.linalg.norm(env.part_pose("nut")[0] - initial["nut"])),
        )
        if stage == "washer":
            preservation["bolt_before_handoff"] = max(
                preservation["bolt_before_handoff"],
                float(np.linalg.norm(env.part_pose("bolt")[0] - initial["bolt"])),
            )
            first_hold = first_hold + 1 if env.last_eval.goals[0].met else 0
        elif first_placement is not None:
            preservation["washer_after_handoff"] = max(
                preservation["washer_after_handoff"],
                float(np.linalg.norm(env.part_pose("washer")[0] - first_placement)),
            )
        if env.protective_stop:
            rejection = "native_protective_stop"
        elif witness.exceeded():
            rejection = "substep_force_momentum_or_power_limit"
        elif max(preservation.values()) > 0.004:
            rejection = "earlier_placement_or_decoy_moved_more_than_4mm"
        elif phase != "test_lift" and test_phase_seen and test_lift[stage] < 0.025:
            rejection = f"{stage}_missing_bilateral_test_lift"
        if rejection or result.done:
            break
        if stage == "washer" and phase == "hold":
            if first_hold < 6:
                rejection = "washer_failed_native_hold_before_bolt_handoff"
                break
            handoff_step = env.step_count
            first_placement = env.part_pose("washer")[0].copy()
            stage = "bolt"
            test_phase_seen = False
            teacher = bolt_teacher(TeacherEnvironment(env, "bolt"), eng.mujoco)
        elif stage == "bolt" and phase == "hold" and teacher.state.phase_step >= 60:
            rejection = "bolt_failed_native_hold"
            break
    goals = (
        [] if env.last_eval is None else [asdict(goal) for goal in env.last_eval.goals]
    )
    if rejection is None and not (result and result.success):
        rejection = "native_episode_incomplete"
    if rejection is None and (
        min(test_lift.values()) < 0.025
        or not all(goal["released"] and goal["at_rest"] for goal in goals)
    ):
        rejection = "missing_per_stage_bilateral_lift_or_release"
    meta = {
        "seed": seed,
        "room": room,
        "initial_hash": initial_hash,
        "initial_parts": poses,
        "measured_final_parts": {
            name: env.part_pose(name)[0].tolist() for name in initial
        },
        "steps": env.step_count,
        "score": float(result.score) if result else 0.0,
        "native_success": bool(result and result.success),
        "native_done": bool(result and result.done),
        "accepted": rejection is None,
        "rejection": rejection,
        "goals": goals,
        "hold_steps": env.hold,
        "protective_stop": env.protective_stop,
        "safety_peaks": env.safety_peaks,
        "substep_peaks": witness.peaks(),
        "clamps": dict(clamps),
        "pinch_steps": dict(pinch),
        "verified_test_lift_m": test_lift,
        "max_distractor_displacement_m": preservation,
        "retry_start": None,
        "washer_hold_before_handoff": first_hold,
    }
    if record_geometry:
        meta["release_geometry"] = releases
        meta["washer_to_bolt_handoff_step"] = handoff_step
        meta["native_order_ok"] = env.last_eval.order_ok
        meta["phase_steps"] = dict(Counter(phases))
    journal = {
        "requested": np.array(requested, dtype=np.float64).reshape(-1, 7),
        "action": np.array(actions, dtype=np.float64).reshape(-1, 7),
        "state": np.array(states, dtype=np.float64).reshape(-1, 7),
        "state_hash": np.array(hashes, dtype="U64"),
        "phase": np.array(phases, dtype="U32"),
    }
    if record_geometry:
        meta["geometry_log_alignment"] = "post_action"
        meta["geometry_part_order"] = ["washer", "bolt"]
        seat = env.seats[env.task.goals[0].seat]
        meta["fixture_bore_xyz_m"] = [*seat.xy, seat.top_z]
        journal.update(
            {
                field: np.array(values)
                for field, values in zip(geometry_fields, zip(*geometry), strict=True)
            }
        )
    return meta, journal


def task_for(tt, size, family):
    """Validate an isolated team task through the organiser's public parser."""
    if family not in {"washer_on_bolt", "washer_then_bolt"}:
        raise ValueError(f"Unknown assembly family {family}")
    bolt, washer, bore = PAIRS[size]
    parts = [
        {
            "id": "bolt",
            "part": bolt,
            "spawn": {
                "xy": [0.72, -0.25],
                "jitter": [0.015, 0.015],
                "yaw_jitter_deg": 90,
                "pose": "standing" if family == "washer_on_bolt" else "lying",
            },
        },
        {
            "id": "washer",
            "part": washer,
            "spawn": {
                "xy": [0.52, -0.25],
                "jitter": [0.015, 0.015],
                "yaw_jitter_deg": 90,
            },
        },
        {
            "id": "nut",
            "part": "nut_m24",
            "spawn": {
                "xy": [0.87, -0.07],
                "jitter": [0.01, 0.01],
                "yaw_jitter_deg": 90,
            },
        },
    ]
    goals = (
        [{"part": "washer", "on": "bolt"}]
        if family == "washer_on_bolt"
        else [
            {"part": "washer", "seat": bore},
            {"part": "bolt", "seat": bore, "on": "washer"},
        ]
    )
    instruction = (
        "Put the washer over the standing bolt's shank onto its head. Leave the nut in place."
        if family == "washer_on_bolt"
        else "Centre the washer over the matching round bore, then seat the bolt through it. Leave the nut in place."
    )
    return tt.TableTask.from_json(
        {
            "task_id": f"expanded_{family}_{size}",
            "kind": "tabletop",
            "visibility": "public",
            "instruction": instruction,
            "parts": parts,
            "goals": goals,
            "decoys": [
                {"part": "nut", "not_in": ["tray", "hex_m24", "hex_m30", "hex_m36"]}
            ],
            "ordered": family == "washer_then_bolt",
        },
        default_visibility="public",
    )


def staged_trial(eng, task, seed, size, family):
    """Stage native goal poses and test stability with the arm held at home."""
    if not SEED_START <= seed < SEED_STOP:
        raise ValueError(
            f"Assembly training-probe seed must be in [{SEED_START}, {SEED_STOP})"
        )
    check_seed(seed)
    env = eng.TabletopEnv(task)
    try:
        env.render = False
        env.configure_episode("three_view", 1200, None)
        env.reset(seed, options={"profile": "public", "room": "workshop"})
        initial_hash = env.state_hash()
        initial = {
            name: env.part_pose(name)[0].copy() for name in ("bolt", "washer", "nut")
        }
        env._seat_goals(env.data)
        eng.mujoco.mj_forward(env.model, env.data)
        staged_hash = env.state_hash()
        staged = {name: env.part_pose(name)[0].copy() for name in initial}
        (parsed,) = eng.schema.parse_action(wire_action([0.0] * 6 + [1.0]))
        observations = []
        for _ in range(60):
            result = env.step(parsed)
            observations.append(
                {
                    "step": env.step_count,
                    "success": bool(result.success),
                    "goals": [asdict(g) for g in env.last_eval.goals],
                    "protective_stop": env.protective_stop,
                }
            )
            if result.done:
                break
        final = {name: env.part_pose(name)[0].copy() for name in initial}
        bolt, washer, bore = PAIRS[size]
        b, w, seat = task.part("bolt").part, task.part("washer").part, env.seats[bore]
        force_ok = env.safety_peaks["tcp_force_n"] <= 150.0
        return {
            "seed": seed,
            "family": family,
            "size": size,
            "split": "train_diagnostic_only",
            "training_eligible": False,
            "imitation_windows": 0,
            "intervention": "direct assignment of all native goal poses before open-gripper holds",
            "physically_executed_manipulation": False,
            "source_parts": {"bolt": bolt, "washer": washer, "nut": "nut_m24"},
            "native_task": task.task_id,
            "fits": {
                "shank_diameter_m": b.diameter,
                "washer_bore_m": w.hole,
                "head_across_flats_m": b.across_flats,
                "washer_outside_m": w.outer_diameter,
                "fixture_bore_m": seat.diameter,
                "fixture_chamfer_m": seat.chamfer,
                "fixture_depth_m": seat.top_z - seat.floor_z,
                "bolt_length_m": b.length,
                "shank_radial_play_m": (w.hole - b.diameter) / 2,
            },
            "initial_hash": initial_hash,
            "staged_hash": staged_hash,
            "final_hash": env.state_hash(),
            "staged_xyz_m": {name: value.tolist() for name, value in staged.items()},
            "final_xyz_m": {name: value.tolist() for name, value in final.items()},
            "final_displacement_from_staged_m": {
                name: float(np.linalg.norm(final[name] - staged[name]))
                for name in final
            },
            "nut_displacement_from_reset_m": float(
                np.linalg.norm(final["nut"] - initial["nut"])
            ),
            "passive_goal_stable": bool(
                result.success and not env.protective_stop and force_ok
            ),
            "passive_native_score": float(result.score),
            "hold_steps": env.hold,
            "safety_peaks": env.safety_peaks,
            "protective_stop": env.protective_stop,
            "observations": observations,
        }
    finally:
        env.close()


def collect_shard(args, output):
    """Export assembly attempts through the shared native safety and replay gates."""
    cases = []
    for seed in args.seeds:
        if not SEED_START <= seed < SEED_STOP:
            raise ValueError("Outside the assembly training reservation")
        sequence = getattr(args, "assembly_sequence", False)
        if sequence and seed not in range(21860516, 21860522):
            raise ValueError(
                "Ordered assembly pilot uses declared seeds 21860516 through 21860521"
            )
        family = "washer_then_bolt" if sequence else "washer_on_bolt"
        for size in getattr(args, "assembly_sizes", (24,)):
            cases.append((seed, size, family))
    return collect_cases(output, cases)


def collect_cases(output, cases, *, run_sequence=sequence_rollout):
    """Execute declared training cases and replay their labels on a fresh native engine."""
    from contextlib import closing

    from data_pipeline.expanded_native.collect import replay, rollout
    from data_pipeline.public_curriculum import collect as stock
    from training.playground_fit_data import sha256

    eng = engine.load()
    from rc_engine.tasks import tabletop as tt

    episodes, windows = [], []
    (output / "episodes").mkdir()
    for seed, size, family in cases:
        sequence = family == "washer_then_bolt"
        task = task_for(tt, size, family)
        parent = f"expanded-native-{family}-{seed}-{size}"
        group = f"expanded-native-assembly-{seed}"
        folder = output / "episodes" / parent
        folder.mkdir()

        def make_env(task=task):
            env = eng.TabletopEnv(task)
            env.render = False
            env.configure_episode("three_view", 1200, None)
            if not env.enforce_safety_stop:
                env.close()
                raise ValueError("Assembly collector requires enforced native safety")
            return env

        with closing(make_env()) as env:
            if sequence:
                meta, journal = run_sequence(eng, env, seed, "workshop")
            else:
                meta, journal = rollout(
                    eng, env, seed, "workshop", "washer", AssemblyRingTeacher
                )
        trajectory = folder / "trajectory.npz"
        np.savez_compressed(trajectory, **journal)
        stock.write(folder / "attempt.json", meta)
        with closing(make_env()) as env:
            calls, fingerprint = replay(
                eng, env, seed, "workshop", meta, journal, folder
            )
        provenance = {
            "parent": parent,
            "scene_group": group,
            "seed": seed,
            "room": "workshop",
            "split": "train",
            "catalog_split": "development",
            "panel": "expanded_native_train",
            "family": family,
            "task": family,
            "object_id": PAIRS[size][1],
            "target": "washer",
            "seat": PAIRS[size][2] if sequence else "standing_bolt",
            "instruction": task.instruction,
            "posture": "flat",
            "planned_posture": "lying",
            "variant": "reacquired" if meta["retry_start"] else "native",
        }
        entry = dict(
            meta,
            **{key: value for key, value in provenance.items() if key not in meta},
            reset_views=fingerprint,
            replayed=True,
            trajectory=str(trajectory.relative_to(output)),
            trajectory_sha256=sha256(trajectory),
            physical={
                "accepted": meta["accepted"],
                "released": bool(
                    meta["goals"] and all(goal["released"] for goal in meta["goals"])
                ),
            },
            scene_parts=[
                {"name": part.name, "id": part.part.part_id} for part in task.parts
            ],
            windows=len(calls),
        )
        if calls:
            derived = {"family", "instruction", "panel", "source", "file", "sha256"}
            case = {
                key: value for key, value in provenance.items() if key not in derived
            }
            rows = stock.windows(
                case,
                folder,
                dict(meta, instruction=task.instruction, calls=calls),
                journal,
            )
            for row in rows:
                row["panel"] = provenance["panel"]
                original = folder / row["file"]
                row["file"] = f"{parent}-{row['frame']:04}.npz"
                original.rename(output / row["file"])
            windows.extend(rows)
        stock.write(folder / "episode.json", entry)
        episodes.append(entry)
        print(
            seed,
            family,
            size,
            meta["accepted"],
            meta["rejection"],
            meta["steps"],
            len(calls),
            meta["substep_peaks"],
            flush=True,
        )
    return episodes, windows, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED_START])
    parser.add_argument(
        "--sizes", type=int, nargs="+", choices=tuple(PAIRS), default=list(PAIRS)
    )
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    eng = engine.load(args.engine)
    from rc_engine.tasks import tabletop as tt

    report = {
        "runtime": engine.provenance(eng),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "training_eligible": False,
        "imitation_windows": 0,
        "evidence": "native parser fit checks and staged passive physical stability",
        "rows": [],
    }
    for seed in args.seeds:
        families = ("washer_on_bolt", "washer_then_bolt")
        for family in families:
            for size in args.sizes:
                task = task_for(tt, size, family)
                row = staged_trial(eng, task, seed, size, family)
                report["rows"].append(row)
                print(
                    seed,
                    family,
                    size,
                    row.get("accepted", row.get("passive_goal_stable")),
                    row["hold_steps"],
                    flush=True,
                )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
