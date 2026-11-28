"""Train-only executed bolt-to-bore then matching-nut-to-pocket demonstrations."""

import sys
from collections import Counter
from dataclasses import asdict

import numpy as np

from data_pipeline.native_nut_engagement import primitives
from data_pipeline.sim import engine, fixture_composition
from data_pipeline.sim.seeds import check_seed

from . import assembly, mixed, ordered
from .collect import Witness, collect_mixed, measured, wire_step

TRAIN = range(21861100, 21861108)
SOURCE_MODULES = (
    ordered,
    assembly,
    ordered.thin_washer,
    mixed,
    primitives,
    fixture_composition,
)
STAGES = ("bolt", "nut")
TEACHER = {"bolt": ordered.TangentBoreTeacher}


def plan(seed):
    if seed not in TRAIN:
        raise ValueError("Outside the no-washer bolt-then-nut training reservation")
    i = seed - TRAIN.start
    size = (24, 30)[i % 2]
    decoy = (36, 24)[i % 2]
    locations = (
        ([0.66, -0.29], [0.51, -0.22], [0.85, -0.10]),
        ([0.71, -0.28], [0.84, -0.16], [0.54, -0.27]),
        ([0.75, -0.25], [0.53, -0.27], [0.87, -0.13]),
        ([0.69, -0.31], [0.86, -0.13], [0.56, -0.22]),
    )
    spots = locations[(i // 2) % 4]
    assets = (
        f"bolt_m{size}x{70 if size == 24 else 100}",
        f"nut_m{size}",
        f"nut_m{decoy}",
    )
    parts = [
        {
            "id": name,
            "part": asset,
            "spawn": {
                "xy": xy,
                "jitter": [0.018, 0.011],
                "yaw_jitter_deg": 80,
                "pose": "lying",
            },
        }
        for name, asset, xy in zip(("bolt", "nut", "other"), assets, spots, strict=True)
    ]
    instruction = f"First insert the M{size} bolt in its matching round bore. Keep it seated while placing the matching M{size} nut in its hex pocket. Leave the other nut in place."
    return (
        parts,
        [("bolt", f"bore_m{size}", instruction, "bolt_then_nut")],
        ("workshop", "office", "industrial_bay", "real_cell")[(i + i // 4) % 4],
    )


def environment(eng, seed, fork):
    from rc_engine.tasks.tabletop import TableTask

    parts, forks, _ = plan(seed)
    if fork != forks[0]:
        raise ValueError("Undeclared training task")
    _, seat, instruction, _ = fork
    pocket = seat.replace("bore_", "hex_")
    task = TableTask.from_json(
        {
            "task_id": "train_bolt_then_nut",
            "visibility": "public",
            "instruction": instruction,
            "parts": parts,
            "goals": [{"part": "bolt", "seat": seat}, {"part": "nut", "seat": pocket}],
            "ordered": True,
            "decoys": [
                {"part": "other", "not_in": ["hex_m24", "hex_m30", "hex_m36", "tray"]}
            ],
        }
    )
    env = eng.TabletopEnv(task)
    env.render = False
    env.configure_episode("three_view", 1200, None)
    if not env.enforce_safety_stop:
        env.close()
        raise ValueError("Require native protective stop")
    return env


def rollout(eng, env, seed, room, target, factory):
    raw = env.reset(seed, {"profile": "public", "room": room})
    initial_hash = env.state_hash()
    initial = {p: env.part_pose(p) for p in env.part_body}
    poses = {
        p: {"xyz_m": state[0].tolist(), "rot": state[1].tolist()}
        for p, state in initial.items()
    }
    witness = Witness(env)
    stage = "bolt"
    teacher = factory(fixture_composition.TeacherEnvironment(env, stage), eng.mujoco)
    data = {
        f: []
        for f in (
            "requested",
            "action",
            "state",
            "phase",
            "state_hash",
            "bilateral",
            "native_goal_met",
            "bolt_xyz",
            "bolt_tip_xyz",
            "nut_xyz",
            "other_xyz",
        )
    }
    lifts = {s: 0.0 for s in STAGES}
    releases = {}
    holding = set()
    pinch, gap, longest, held, bilateral_held, clamps = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    drift = {"other": 0.0, "nut_before_handoff": 0.0, "bolt_after_handoff": 0.0}
    handoff = None
    consecutive = 0
    placed = None
    rejection = None
    samples = 0
    native_measure = env._safety.measure

    def measure(native):
        nonlocal samples
        samples += 1
        return native_measure(native)

    env._safety.measure = measure
    while env.step_count < 1200:
        i = env.step_count
        delta, grip, phase = teacher.act(i)
        if phase == "release" and stage not in releases:
            part = env.part_pose(stage)[0]
            point = env.bolt_points(stage)["tip"] if stage == "bolt" else part
            seat = env.seats[env.task.goals[STAGES.index(stage)].seat]
            releases[stage] = {
                "step": i,
                "bilateral_before_open": len(witness.observe(env).get(stage, ())) == 2,
                "height_above_fixture_m": float(point[2] - seat.top_z),
                "lateral_distance_to_seat_m": float(
                    np.linalg.norm(point[:2] - seat.xy)
                ),
                "explicit_open": grip == 1.0,
            }
            holding.discard(stage)
        row = np.r_[delta, grip]
        data["state"].append(measured(raw))
        result, applied = wire_step(eng, env, row)
        teacher.observe(env.target)
        raw = result.obs
        clamps.update(result.limits["speed_scaled"])
        contact = witness.observe(env)
        xyz = {p: env.part_pose(p)[0] for p in initial}
        post = {
            "requested": row,
            "action": applied,
            "phase": stage + "." + phase,
            "state_hash": env.state_hash(),
            "bilateral": [len(contact.get(p, ())) == 2 for p in STAGES],
            "native_goal_met": [g.met for g in env.last_eval.goals],
            "bolt_xyz": xyz["bolt"],
            "nut_xyz": xyz["nut"],
            "other_xyz": xyz["other"],
            "bolt_tip_xyz": env.bolt_points("bolt")["tip"],
        }
        for key, value in post.items():
            data[key].append(value)
        bilateral = len(contact.get(stage, ())) == 2
        if bilateral:
            pinch[stage] += 1
            if phase == "test_lift":
                lifts[stage] = max(
                    lifts[stage], float(xyz[stage][2] - initial[stage][0][2])
                )
                if lifts[stage] >= 0.025:
                    holding.add(stage)
        if stage in holding:
            held[stage] += 1
            bilateral_held[stage] += int(bilateral)
            gap[stage] = 0 if bilateral else gap[stage] + 1
            longest[stage] = max(longest[stage], gap[stage])
        drift["other"] = max(
            drift["other"], float(np.linalg.norm(xyz["other"] - initial["other"][0]))
        )
        if handoff is None:
            consecutive = consecutive + 1 if env.last_eval.goals[0].met else 0
            drift["nut_before_handoff"] = max(
                drift["nut_before_handoff"],
                float(np.linalg.norm(xyz["nut"] - initial["nut"][0])),
            )
        else:
            drift["bolt_after_handoff"] = max(
                drift["bolt_after_handoff"], float(np.linalg.norm(xyz["bolt"] - placed))
            )
        if env.protective_stop:
            rejection = "native_protective_stop"
        elif witness.exceeded():
            rejection = "substep_safety_limit"
        elif max(drift.values()) > 0.004:
            rejection = "prior_or_decoy_moved_more_than_4mm"
        elif handoff is not None and not env.last_eval.goals[0].met:
            rejection = "bolt_left_native_settled_goal"
        elif longest[stage] > 2:
            rejection = stage + "_lost_transport_grasp"
        elif stage in releases and not (
            releases[stage]["bilateral_before_open"]
            and releases[stage]["explicit_open"]
        ):
            rejection = stage + "_unverified_release"
        elif (
            stage == "bolt"
            and stage in releases
            and releases[stage]["height_above_fixture_m"] >= 0
        ):
            rejection = "bolt_not_guided_into_bore"
        if rejection or result.done:
            break
        if phase == "hold":
            if (
                stage == "bolt"
                and consecutive >= eng.HOLD_STEPS
                and lifts["bolt"] >= 0.025
            ):
                handoff = env.step_count
                placed = xyz["bolt"].copy()
                stage = "nut"
                teacher = primitives.ClearPocketTeacher(
                    fixture_composition.TeacherEnvironment(env, stage), eng.mujoco
                )
            else:
                rejection = stage + "_missing_native_handoff_or_finish"
                break
    goals = [asdict(g) for g in env.last_eval.goals]
    if rejection is None and not (
        result.success
        and env.last_eval.order_ok
        and env.hold >= eng.HOLD_STEPS
        and handoff is not None
        and all(g["met"] and g["released"] and g["at_rest"] for g in goals)
        and all(s in releases and lifts[s] >= 0.025 and held[s] > 0 for s in STAGES)
        and samples == env.step_count * 10
    ):
        rejection = "incomplete_native_or_physical_evidence"
    meta = {
        "seed": seed,
        "room": room,
        "initial_hash": initial_hash,
        "initial_parts": poses,
        "measured_final_parts": {p: env.part_pose(p)[0].tolist() for p in initial},
        "steps": env.step_count,
        "score": float(result.score),
        "native_success": bool(result.success),
        "native_done": bool(result.done),
        "accepted": rejection is None,
        "rejection": rejection,
        "goals": goals,
        "hold_steps": env.hold,
        "native_order_ok": env.last_eval.order_ok,
        "protective_stop": env.protective_stop,
        "safety_peaks": env.safety_peaks,
        "substep_peaks": witness.peaks(),
        "safety_sample_count": samples,
        "clamps": dict(clamps),
        "pinch_steps": dict(pinch),
        "verified_test_lift_m": lifts,
        "release_geometry": releases,
        "max_distractor_displacement_m": drift,
        "retry_start": None,
        "bolt_to_nut_handoff_step": handoff,
        "bolt_hold_before_handoff": consecutive,
        "geometry_log_alignment": "post_action",
        "geometry_part_order": list(STAGES),
        "phase_steps": dict(Counter(data["phase"])),
        "transport_grasp": {
            s: {
                "transport_steps": held[s],
                "bilateral_steps": bilateral_held[s],
                "maximum_consecutive_missed_contacts": longest[s],
            }
            for s in STAGES
        },
    }
    return meta, {k: np.asarray(v) for k, v in data.items()}


def collect_shard(args, output):
    for seed in args.seeds:
        check_seed(seed)
    return collect_mixed(
        engine.load(),
        output,
        args.seeds,
        curriculum=sys.modules[__name__],
        prefix="bolt-then-nut",
    )
