"""Held-out native evaluation: preserve a seated bolt and pocket the matching nut."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.expanded_native.collect import PACK, Witness, record_frame, wire_step
from data_pipeline.expanded_native.ordered import TangentBoreTeacher
from data_pipeline.expanded_native.release import exclusion_index
from data_pipeline.native_nut_engagement.primitives import ClearPocketTeacher
from data_pipeline.sim import engine
from data_pipeline.sim.fixture_composition import TeacherEnvironment
from data_pipeline.sim.seeds import check_seed
from training.playground_fit_data import sha256

SEEDS = range(31861000, 31861012)
MODES = ("oracle", "hover", "wrong_nut")
ROOMS = ("workshop", "office", "industrial_bay", "real_cell")
ROOT = Path(__file__).resolve().parents[2]


def case_for(seed):
    if seed not in SEEDS:
        raise ValueError("Expected reserved evaluation seed 31861000–31861011")
    i = seed - SEEDS.start
    size = (24, 30)[i % 2]
    other = 30 if size == 24 else 24
    spots = ([0.52, -0.25], [0.86, -0.15])
    nut_xy, decoy_xy = spots if i % 4 < 2 else spots[::-1]

    def part(name, asset, xy):
        return {
            "id": name,
            "part": asset,
            "spawn": {
                "xy": xy,
                "jitter": [0.012, 0.014],
                "yaw_jitter_deg": 70,
                "pose": "lying",
            },
        }

    parts = [
        part("bolt", f"bolt_m{size}x{70 if size == 24 else 100}", [0.72, -0.28]),
        part("nut", f"nut_m{size}", nut_xy),
        part("other", f"nut_m{other}", decoy_xy),
    ]
    spec = {
        "task_id": "heldout_matching_nut",
        "visibility": "public",
        "instruction": f"Leave the seated M{size} bolt in place. Put the matching M{size} nut into its hex pocket and leave the other nut where it is.",
        "parts": parts,
        "goals": [
            {"part": "bolt", "seat": f"bore_m{size}"},
            {"part": "nut", "seat": f"hex_m{size}"},
        ],
        "ordered": True,
        "decoys": [
            {"part": "other", "not_in": ["tray", "hex_m24", "hex_m30", "hex_m36"]}
        ],
    }
    return spec, ROOMS[(i + i // 4) % len(ROOMS)]


def environment(eng, seed):
    from rc_engine.tasks.tabletop import TableTask

    spec, _ = case_for(seed)
    env = eng.TabletopEnv(TableTask.from_json(spec))
    env.configure_episode("three_view", 1200, None)
    if not env.enforce_safety_stop:
        env.close()
        raise ValueError("Require RC_SAFETY_STOP=enforce")
    return env


class SafetySamples(Witness):
    def __init__(self, env):
        self.count = 0
        super().__init__(env)

    def measure(self, data):
        self.count += 1
        return super().measure(data)


def apply(eng, env, teacher, row, phase, actions, hashes, phases):
    result, applied = wire_step(eng, env, row)
    teacher.observe(env.target)
    actions.append(applied)
    hashes.append(env.state_hash())
    phases.append(phase)
    return result


def prepare(eng, env, seed, *, render=False):
    """Execute common setup and leave the live native world at a settled, released bolt."""
    _, room = case_for(seed)
    env.render = render
    env.reset(seed, {"profile": "public", "room": room})
    env.render = False
    initial_hash = env.state_hash()
    samples = SafetySamples(env)
    teacher = TangentBoreTeacher(TeacherEnvironment(env, "bolt"), eng.mujoco)
    actions, hashes, phases = [], [], []
    start = {part: env.part_pose(part)[0] for part in ("bolt", "nut", "other")}
    drift = {"nut": 0.0, "other": 0.0}
    lift = 0.0
    consecutive = 0
    prepared = False
    while env.step_count < 1200:
        dq, grip, phase = teacher.act(env.step_count)
        result = apply(
            eng, env, teacher, np.r_[dq, grip], phase, actions, hashes, phases
        )
        for part, previous in drift.items():
            drift[part] = max(
                previous, float(np.linalg.norm(env.part_pose(part)[0] - start[part]))
            )
        if phase == "test_lift" and len(samples.observe(env).get("bolt", ())) == 2:
            lift = max(lift, float(env.part_pose("bolt")[0][2] - start["bolt"][2]))
        consecutive = consecutive + 1 if env.last_eval.goals[0].met else 0
        if result.done or samples.exceeded() or max(drift.values()) > 0.004:
            break
        if phase == "hold":
            prepared = consecutive >= eng.HOLD_STEPS and lift >= 0.025
            break
    record = {
        "prepared": prepared,
        "initial_hash": initial_hash,
        "handoff_hash": env.state_hash(),
        "steps": env.step_count,
        "bilateral_bolt_lift_m": lift,
        "consecutive_native_bolt_hold": consecutive,
        "nut_displacements_m": drift,
        "part_xyz_m": {p: env.part_pose(p)[0].tolist() for p in start},
        "safety_peaks": samples.peaks(),
        "safety_sample_count": samples.count,
        "protective_stop": env.protective_stop,
        "phases": dict(Counter(phases)),
    }
    return samples, record, (actions, hashes, phases)


def observation(env):
    """Current three-camera policy observation from the prepared native environment."""
    old = env.render
    try:
        env.render = True
        return env._obs()
    finally:
        env.render = old


def choose_teacher(eng, env, which):
    # Change only what this oracle aims at. The actual environment always retains
    # the same true instruction, finished scene, decoys, and native scorer.
    view = TeacherEnvironment(env, "nut")
    if which == "other":
        part = env.task.part(which)
        goal = replace(
            view.task.goals[0],
            part=which,
            seat="hex_" + part.part.part_id.removeprefix("nut_"),
        )
        view.task = replace(view.task, parts=(part,), goals=(goal,))
    return ClearPocketTeacher(view, eng.mujoco)


def evaluate(eng, env, samples, mode):
    selected = "other" if mode == "wrong_nut" else "nut"
    teacher = choose_teacher(eng, env, selected)
    origin = {p: env.part_pose(p)[0] for p in ("bolt", "nut", "other")}
    drift = {p: 0.0 for p in origin}
    pinch = Counter()
    lift = 0.0
    hovering = 0
    started = env.step_count
    bolt_unseated = 0
    actions, hashes, phases = [], [], []
    duration = env.step_count
    while env.step_count < 1200:
        dq, grip, phase = teacher.act(env.step_count)
        if mode == "hover" and phase == "lower":
            dq, grip, phase = np.zeros(6), 0.0, "hover"
            hovering += 1
        result = apply(
            eng, env, teacher, np.r_[dq, grip], phase, actions, hashes, phases
        )
        for p, previous in drift.items():
            drift[p] = max(
                previous, float(np.linalg.norm(env.part_pose(p)[0] - origin[p]))
            )
        touching = samples.observe(env)
        for p, pads in touching.items():
            if len(pads) == 2:
                pinch[p] += 1
        if phase == "test_lift" and len(touching.get(selected, ())) == 2:
            lift = max(lift, float(env.part_pose(selected)[0][2] - origin[selected][2]))
        bolt_unseated += int(not env.last_eval.goals[0].met)
        if (
            result.done
            or samples.exceeded()
            or hovering == 20
            or (phase == "hold" and teacher.state.phase_step >= 20)
        ):
            break
    goals = [asdict(g) for g in env.last_eval.goals]
    accepted = bool(
        result.success
        and not samples.exceeded()
        and not env.protective_stop
        and max(drift["bolt"], drift["other"]) <= 0.004
        and bolt_unseated == 0
        and lift >= 0.025
        and pinch["nut"]
        and all(g["met"] and g["released"] and g["at_rest"] for g in goals)
    )
    return {
        "mode": mode,
        "success": accepted,
        "native_success": result.success,
        "native_score_including_setup": result.score,
        "native_order_ok": env.last_eval.order_ok,
        "violations": env.last_eval.violations,
        "candidate_steps": env.step_count - started,
        "setup_steps": duration,
        "goals": goals,
        "hold_steps": env.hold,
        "protective_stop": env.protective_stop,
        "safety_peaks": samples.peaks(),
        "safety_sample_count": samples.count,
        "bilateral_pad_steps": dict(pinch),
        "selected": selected,
        "selected_test_lift_m": lift,
        "max_displacement_m": drift,
        "bolt_unseated_steps": bolt_unseated,
        "final_hash": env.state_hash(),
        "phases": dict(Counter(phases)),
    }, (actions, hashes, phases)


def save_trace(path, trace):
    actions, hashes, phases = trace
    np.savez_compressed(
        path,
        applied=np.asarray(actions),
        state_hash=np.asarray(hashes),
        phase=np.asarray(phases),
    )
    return sha256(path)


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if len(args.seeds) != len(set(args.seeds)) or any(
        s not in SEEDS for s in args.seeds
    ):
        raise ValueError("Invalid evaluation seed selection")
    prior, hashes, exclusions = exclusion_index(args.frozen_index, args.exclude)
    for seed in SEEDS:
        check_seed(seed)
    if set(SEEDS) & prior:
        raise ValueError("Evaluation seeds overlap exclusion membership")
    eng = engine.load()
    runtime = engine.provenance(eng)
    if (
        runtime["bundle_published_from"] != PACK
        or os.environ.get("RC_SAFETY_STOP") != "enforce"
    ):
        raise ValueError("Wrong engine pack or safety setting")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        root = Path(temp) / "suite"
        root.mkdir()
        layouts = []
        for seed in args.seeds:
            folder = root / str(seed)
            folder.mkdir()
            spec, room = case_for(seed)
            case = {
                "seed": seed,
                "room": room,
                "task": spec,
                "split": "scorer_calibration"
                if seed < SEEDS.start + 3
                else "heldout_local_eval_only",
                "outcomes": [],
            }
            for mode in MODES:
                with closing(environment(eng, seed)) as env:
                    witness, setup, trace = prepare(
                        eng, env, seed, render=mode == "oracle"
                    )
                    if (
                        setup["initial_hash"] in hashes
                        or setup["handoff_hash"] in hashes
                    ):
                        raise ValueError("Known excluded layout fingerprint")
                    if mode == "oracle":
                        case["setup"] = setup
                        case["prelude_trace_sha256"] = save_trace(
                            folder / "prelude.npz", trace
                        )
                        if setup["prepared"]:
                            case["current_and_goal"] = record_frame(
                                eng, env, observation(env), folder, 0
                            )
                    elif setup["handoff_hash"] != case["setup"]["handoff_hash"]:
                        raise ValueError("Baseline start differs from oracle")
                    if not setup["prepared"]:
                        break
                    result, trace = evaluate(eng, env, witness, mode)
                    result["trace_sha256"] = save_trace(folder / (mode + ".npz"), trace)
                    case["outcomes"].append(result)
                    print(
                        seed,
                        mode,
                        result["success"],
                        result["native_success"],
                        result["selected_test_lift_m"],
                        result["safety_peaks"],
                        flush=True,
                    )
            layouts.append(case)
        (root / "report.json").write_text(
            json.dumps(
                {
                    "runtime": runtime,
                    "code_commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                    ).strip(),
                    "evaluation_source_sha256": sha256(Path(__file__)),
                    "teacher_source_sha256": sha256(
                        Path(__file__).with_name("primitives.py")
                    ),
                    "protocol": "Physically seat the bolt with a common oracle prelude; score the nut operation from the verified handoff. A hex pocket is a separate assembly destination. Nut threading is unsupported by this engine.",
                    "command": sys.argv,
                    "training_windows": 0,
                    "layouts": layouts,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        (root / "isolation.json").write_text(
            json.dumps(
                {
                    "reserved_seeds": list(SEEDS),
                    "executed_seeds": args.seeds,
                    "training_windows": 0,
                    "matched_excluded_seeds": 0,
                    "matched_excluded_reset_hashes": 0,
                    "exclusion_sources": exclusions,
                    "main_eval_config_sha256": sha256(ROOT / "configs/evaluation.json"),
                },
                indent=2,
            )
            + "\n"
        )
        root.rename(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--frozen-index", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    run(parser.parse_args())
