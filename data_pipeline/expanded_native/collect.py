"""Execute, replay, and export immutable mixed native demonstration shards."""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import os
import subprocess
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.expanded_native import mixed
from data_pipeline.public_curriculum import collect as stock
from data_pipeline.sim import engine
from data_pipeline.sim.replay import wire_action
from data_pipeline.sim.seeds import check_seed
from data_pipeline.sim.teacher import UnsupportedScene
from training.playground_fit_data import sha256

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ROOT = Path(__file__).resolve().parents[2]
FPS = 20
WINDOW = 16
MAX_STEPS = 1200
MAX_DECOY_DRIFT = 0.004
TEST_LIFT = 0.025
FAMILIES = ("mixed", "nut", "assembly", "thin_washer", "leaning_bolt", "ordered", "bolt_then_nut")


def wire_step(eng, env, requested):
    (action,) = eng.schema.parse_action(wire_action(requested))
    previous = env.target.copy()
    result = env.step(action)
    return result, np.r_[env.target - previous, action.gripper]


def measured(raw):
    return np.r_[raw.joint_pos, raw.gripper]


def json_digest(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


class Witness:
    """Instrument simulator samples while preserving the native stop and scoring paths."""

    def __init__(self, env):
        from rc_engine.arm_limits import SAFETY_LIMITS

        self.safety_limits = SAFETY_LIMITS
        self.peak = np.zeros(len(SAFETY_LIMITS))
        self.pad_ids = {
            env.model.geom(name).id
            for name in ("gripper/left_pad1", "gripper/right_pad1")
        }
        self.sample = env._safety.measure
        env._safety.measure = self.measure

    def measure(self, data):
        values = self.sample(data)
        np.maximum(self.peak, values, out=self.peak)
        return values

    def observe(self, env):
        pairs = {}
        for contact in env.data.contact[: env.data.ncon]:
            for pad, obj in (
                (contact.geom1, contact.geom2),
                (contact.geom2, contact.geom1),
            ):
                if pad in self.pad_ids and obj in env._geom_part:
                    pairs.setdefault(env._geom_part[obj], set()).add(pad)
        return pairs

    def peaks(self):
        return dict(zip(self.safety_limits, self.peak.tolist(), strict=True))

    def exceeded(self):
        return any(self.peak > list(self.safety_limits.values()))


def rollout(eng, env, seed, room, target, factory):
    raw = env.reset(seed, {"profile": "public", "room": room})
    initial_hash = env.state_hash()
    start = {name: env.part_pose(name)[0].copy() for name in env.part_body}
    drift = {name: 0.0 for name in start if name != target}
    witness = Witness(env)
    states, actions, requested, hashes, phase_names = [], [], [], [], []
    poses = {
        name: {"xyz_m": xyz.tolist(), "rot": env.part_pose(name)[1].tolist()}
        for name, xyz in start.items()
    }
    clamps = Counter()
    result, retry_start = None, None
    test_height = float(start[target][2])
    pinch_steps, max_test_lift, max_edge_lift, last_phase = 0, 0.0, 0.0, ""
    retention_checks, retention_bilateral, missing_contact = 0, 0, 0
    release_witnessed = False
    rejection = None
    try:
        teacher = factory(env, eng.mujoco)
    except UnsupportedScene as exc:
        teacher = None
        rejection = str(exc)
    while teacher is not None and env.step_count < MAX_STEPS:
        frame = env.step_count
        dq, gripper, phase = teacher.act(frame)
        if (
            last_phase == "edge_test_lift"
            and phase != last_phase
            and max_edge_lift < TEST_LIFT
        ):
            rejection = "no_bilateral_edge_test_lift"
            break
        if (
            last_phase == "test_lift"
            and phase != last_phase
            and max_test_lift < TEST_LIFT
        ):
            if retry_start is not None:
                rejection = "no_bilateral_test_lift_after_reacquisition"
                break
            retry_start = frame
            test_height = float(env.part_pose(target)[0][2])
            try:
                teacher = factory(env, eng.mujoco, attempt=1)
            except UnsupportedScene as exc:
                rejection = str(exc)
                break
            dq, gripper, phase = teacher.act(frame)
        requires_release = getattr(teacher, "require_release_witness", False)
        if requires_release and phase == "release" and phase != last_phase:
            release_witnessed = len(witness.observe(env).get(target, ())) == 2
            if not release_witnessed:
                rejection = "missing_bilateral_contact_before_release"
                break
        last_phase = phase
        states.append(measured(raw))
        row = np.r_[dq, gripper]
        result, applied = wire_step(eng, env, row)
        teacher.observe(env.target)
        raw = result.obs
        requested.append(row)
        actions.append(applied)
        hashes.append(env.state_hash())
        phase_names.append(phase)
        clamps.update(result.limits["speed_scaled"])
        bilateral = witness.observe(env)
        if requires_release and phase in getattr(
            teacher, "retained_grasp_phases", ("transfer", "align_release")
        ):
            retention_checks += 1
            held = len(bilateral.get(target, ())) == 2
            retention_bilateral += int(held)
            missing_contact = 0 if held else missing_contact + 1
            if missing_contact > 2:
                rejection = "bilateral_grasp_lost_before_release"
        if len(bilateral.get(target, ())) == 2:
            pinch_steps += 1
            if phase == "edge_test_lift":
                max_edge_lift = max(
                    max_edge_lift, float(env.part_pose(target)[0][2]) - test_height
                )
            if phase == "test_lift":
                max_test_lift = max(
                    max_test_lift, float(env.part_pose(target)[0][2]) - test_height
                )
        for name, prior in drift.items():
            drift[name] = max(
                prior, float(np.linalg.norm(env.part_pose(name)[0] - start[name]))
            )
        if result.done or rejection:
            break
        if witness.exceeded():
            rejection = "substep_force_momentum_or_power_limit"
            break
        if max(drift.values(), default=0) > MAX_DECOY_DRIFT:
            rejection = "distractor_moved_more_than_4mm"
            break
        if phase == "hold" and teacher.state.phase_step >= 60:
            rejection = "placement_did_not_hold"
            break
    goals = [] if env.last_eval is None else [asdict(g) for g in env.last_eval.goals]
    if env.protective_stop:
        rejection = "native_protective_stop"
    elif witness.exceeded():
        rejection = "substep_force_momentum_or_power_limit"
    elif max(drift.values(), default=0) > MAX_DECOY_DRIFT:
        rejection = "distractor_moved_more_than_4mm"
    elif result and result.success:
        if max_test_lift < TEST_LIFT or not all(
            g["released"] and g["at_rest"] for g in goals
        ):
            rejection = "missing_bilateral_lift_or_released_rest"
        elif getattr(teacher, "require_release_witness", False) and not release_witnessed:
            rejection = "missing_explicit_release_witness"
    elif rejection is None:
        rejection = "native_episode_incomplete"
    meta = {
        "seed": seed,
        "room": room,
        "initial_hash": initial_hash,
        "initial_parts": poses,
        "measured_final_parts": {
            name: env.part_pose(name)[0].tolist() for name in start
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
        "pinch_steps": pinch_steps,
        "verified_test_lift_m": max_test_lift,
        "verified_edge_test_lift_m": max_edge_lift,
        "max_distractor_displacement_m": drift,
        "retry_start": retry_start,
        "retained_grasp_checks": retention_checks,
        "retained_grasp_bilateral_steps": retention_bilateral,
        "bilateral_contact_before_release": release_witnessed,
    }
    journal = {
        "requested": np.array(requested, dtype=np.float64).reshape(-1, 7),
        "action": np.array(actions, dtype=np.float64).reshape(-1, 7),
        "state": np.array(states, dtype=np.float64).reshape(-1, 7),
        "state_hash": np.array(hashes, dtype="U64"),
        "phase": np.array(phase_names, dtype="U32"),
    }
    return meta, journal


def record_frame(eng, env, raw, seed_folder, frame):
    packet = eng.schema.encode_obs(env.spec, frame, raw, 90)
    current, goals = {}, {}
    for role in stock.ROLES:
        rgb = base64.b64decode(packet["images"][role], validate=True)
        (seed_folder / f"{frame}-{role}.jpg").write_bytes(rgb)
        if frame == 0:
            goal = base64.b64decode(packet["goal"][role], validate=True)
            (seed_folder / f"goal-{role}.jpg").write_bytes(goal)
            current[role] = hashlib.sha256(rgb).hexdigest()
            goals[role] = hashlib.sha256(goal).hexdigest()
    return {
        "current": current,
        "goals": goals,
        "proprio": json_digest(packet["proprio"]),
        "instruction": packet["instruction"],
    }


def replay(eng, env, seed, room, meta, journal, folder, *, render=True):
    env.render = render and meta["accepted"]
    raw = env.reset(seed, {"profile": "public", "room": room})
    if env.state_hash() != meta["initial_hash"]:
        raise ValueError(f"Reset mismatch for {seed}")
    witness = Witness(env)
    calls, fingerprint = [], None
    first = meta["retry_start"] or 0
    last = meta["steps"] - WINDOW
    samples = set(range(first, last + 1, WINDOW))
    if last >= first:
        samples.add(last)
    result = None
    for i, requested in enumerate(journal["requested"]):
        if not np.array_equal(measured(raw), journal["state"][i]):
            raise ValueError(f"Measured state diverged at {seed}/{i}")
        if env.render and (i in samples or i == 0):
            packet = record_frame(eng, env, raw, folder, i)
            if i == 0:
                fingerprint = packet
            if i in samples:
                calls.append({"frame": i, "phase": str(journal["phase"][i])})
        env.render = render and meta["accepted"] and i + 1 in samples
        result, applied = wire_step(eng, env, requested)
        if (
            applied.tobytes() != journal["action"][i].tobytes()
            or env.state_hash() != journal["state_hash"][i]
            or result.done != (meta["native_done"] and i + 1 == meta["steps"])
        ):
            raise ValueError(f"Replay diverged at {seed}/{i}")
        raw = result.obs
    if (
        env.protective_stop != meta["protective_stop"]
        or witness.peaks() != meta["substep_peaks"]
        or (bool(result and result.success), float(result.score) if result else 0.0)
        != (meta["native_success"], meta["score"])
    ):
        raise ValueError(f"Replay outcome or safety diverged for {seed}")
    return calls, fingerprint


def condition_pairs(episodes, journals):
    accepted = [episode for episode in episodes if episode["accepted"]]
    pairs = []
    for i, left in enumerate(accepted):
        for right in accepted[i + 1 :]:
            a, b = left["reset_views"], right["reset_views"]
            same = a["current"] == b["current"] and a["proprio"] == b["proprio"]
            novelty = [
                role for role in stock.ROLES if a["goals"][role] != b["goals"][role]
            ]
            if not same or a["instruction"] == b["instruction"]:
                raise ValueError("Fork reset or instruction mismatch")
            ac, bc = (journals[ep["parent"]]["action"] for ep in (left, right))
            common = min(len(ac), len(bc))
            joint_gap = float(np.abs(ac[:common, :6] - bc[:common, :6]).max())
            path_gap = float(
                np.abs(np.cumsum(ac[:common, :6] - bc[:common, :6], axis=0)).max()
            )
            if not novelty or path_gap < 0.005:
                print(
                    "contrast excluded",
                    left["parent"],
                    right["parent"],
                    "changed cameras",
                    novelty,
                    "max joint gap",
                    joint_gap,
                    flush=True,
                )
                continue
            pairs.append(
                {
                    "scene_group": left["scene_group"],
                    "branches": [left["parent"], right["parent"]],
                    "different_goal_cameras": novelty,
                    "max_joint_difference_rad": joint_gap,
                    "max_commanded_target_difference_rad": path_gap,
                    "first_16_joint_difference_rad": float(
                        np.abs(ac[:WINDOW, :6] - bc[:WINDOW, :6]).max()
                    ),
                    "frame_zero_window_pair": all(
                        ep["retry_start"] is None for ep in (left, right)
                    ),
                }
            )
    return pairs


def collect_mixed(eng, output, seeds, *, curriculum=mixed, prefix="mixed"):
    episodes, windows, contrasts = [], [], []
    (output / "episodes").mkdir()
    for seed in seeds:
        parts, forks, room = curriculum.plan(seed)
        branch_rows, journals = [], {}
        for fork in forks:
            target, seat, instruction, family = fork
            group = f"expanded-native-{prefix}-{seed}"
            parent = f"{group}-{family}"
            folder = output / "episodes" / parent
            folder.mkdir()
            recovery_exercise = (
                seed in getattr(curriculum, "RECOVERY_EXERCISES", ())
                and family == "washer_tray"
            )
            factory = curriculum.TEACHER[target]
            if family == "bolt_tray_standing":
                factory = curriculum.StandingTrayTeacher
            if hasattr(curriculum, "factory_for"):
                factory = curriculum.factory_for(fork, seed)
            if recovery_exercise:
                factory = partial(factory, exercise_recovery=True)
            rollout_for_case = getattr(curriculum, "rollout", rollout)
            with closing(curriculum.environment(eng, seed, fork)) as env:
                meta, journal = rollout_for_case(eng, env, seed, room, target, factory)
            if hasattr(curriculum, "audit"):
                curriculum.audit(meta, journal)
            with closing(curriculum.environment(eng, seed, fork)) as env:
                calls, fingerprint = replay(eng, env, seed, room, meta, journal, folder)
            spec = next(p for p in parts if p["id"] == target)
            shape = meta["initial_parts"][target]["rot"]
            axis = abs(shape[2][0 if target == "bolt" else 2])
            posture = (
                ("flat" if axis < 0.25 else "standing" if axis > 0.90 else "leaning")
                if target == "bolt"
                else ("flat" if axis > 0.9 else "edge_or_tilted")
            )
            provenance = {
                "parent": parent,
                "scene_group": group,
                "seed": seed,
                "room": room,
                "split": "train",
                "catalog_split": "development",
                "panel": "expanded_native_train",
                "family": family,
                "task": family,
                "object_id": spec["part"],
                "target": target,
                "seat": seat,
                "instruction": instruction,
                "posture": posture,
                "planned_posture": spec["spawn"]["pose"],
                "recovery_exercise": recovery_exercise,
                "variant": "reacquired" if meta["retry_start"] else "native",
            }
            trajectory = folder / "trajectory.npz"
            np.savez_compressed(trajectory, **journal)
            entry = dict(
                meta,
                **{k: v for k, v in provenance.items() if k not in meta},
                reset_views=fingerprint,
                replayed=True,
                trajectory=str(trajectory.relative_to(output)),
                trajectory_sha256=sha256(trajectory),
                physical={
                    "accepted": meta["accepted"],
                    "released": bool(meta["goals"] and meta["goals"][0]["released"]),
                },
                scene_parts=parts,
                windows=len(calls),
            )
            if calls:
                shared_fields = {
                    k: v
                    for k, v in provenance.items()
                    if k not in ("family", "instruction", "panel")
                }
                new = stock.windows(
                    shared_fields,
                    folder,
                    dict(meta, instruction=instruction, calls=calls),
                    journal,
                )
                for row in new:
                    row["panel"] = provenance["panel"]
                for row in new:
                    original = folder / row["file"]
                    row["file"] = f"{parent}-{row['frame']:04}.npz"
                    original.rename(output / row["file"])
                windows.extend(new)
            stock.write(folder / "episode.json", entry)
            branch_rows.append(entry)
            journals[parent] = journal
            print(
                seed,
                family,
                posture,
                meta["accepted"],
                meta["rejection"],
                meta["steps"],
                len(calls),
                flush=True,
            )
        if len({ep["initial_hash"] for ep in branch_rows}) != 1:
            raise ValueError(f"Mismatched physical resets for {seed}")
        contrasts.extend(condition_pairs(branch_rows, journals))
        episodes.extend(branch_rows)
    return episodes, windows, contrasts


def verify_loader(output, rows, validation=None):
    from training.transfer_fit_data import validate

    for row in rows:
        path = output / row["file"]
        if sha256(path) != row["sha256"] or row["split"] != "train":
            raise ValueError(f"Unexpected training window {path}")
        with np.load(path, allow_pickle=False) as item:
            validate(item)
    if validation is None or not rows:
        return {"windows_validated": len(rows), "combined_fit_loader_checked": False}
    from training.playground_fit import read_manifest

    combined, _, arrays = read_manifest([validation, output])
    return {
        "windows_validated": len(rows),
        "combined_fit_loader_checked": True,
        "combined_windows": len(combined),
        "train": sum(r["split"] == "train" for r in combined),
        "loaded_arrays": len(arrays),
        "reference_manifest_sha256": sha256(validation / "manifest.json"),
    }


def collect(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Seeds must be unique")
    for seed in args.seeds:
        check_seed(seed)
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Set RC_SAFETY_STOP=enforce")
    eng = engine.load()
    runtime = engine.provenance(eng)
    if runtime["bundle_published_from"] != PACK:
        raise ValueError("Wrong participant pack revision")
    base_revision = os.environ.get("EXPANDED_NATIVE_CODE_REVISION")
    if base_revision is None:
        base_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    adapter = importlib.import_module(f"data_pipeline.expanded_native.{args.family}")
    files = [
        Path(__file__),
        Path(mixed.__file__),
        Path(stock.__file__),
        Path(adapter.__file__),
    ]
    # Adapters declare their helper modules so the recorded identity includes
    # every teacher used by a staged trajectory, including imported primitives.
    files.extend(Path(module.__file__) for module in getattr(adapter, "SOURCE_MODULES", ()))
    files.extend(
        ROOT / "data_pipeline" / "sim" / name
        for name in (
            "engine.py",
            "teacher.py",
            "nut_teacher.py",
            "fixture_bolt_teacher.py",
        )
    )
    source_hashes = {
        str(path.resolve().relative_to(ROOT)): sha256(path) for path in files
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temporary:
        output = Path(temporary) / "shard"
        output.mkdir()
        if args.family == "mixed":
            episodes, windows, pairs = collect_mixed(eng, output, args.seeds)
        else:
            episodes, windows, pairs = adapter.collect_shard(args, output)
        if any(sha256(ROOT / rel) != digest for rel, digest in source_hashes.items()):
            raise ValueError("Collector source changed during execution")
        source = {
            "family": args.family,
            "code_revision": base_revision,
            "runtime": runtime,
            "fps": FPS,
            "horizon": WINDOW,
            "safety": "enforce",
            "camera_order": list(stock.ROLES),
            "source_sha256": source_hashes,
            "episodes": {
                ep["parent"]: {
                    key: ep[key]
                    for key in (
                        "replayed",
                        "physical",
                        "split",
                        "family",
                        "object_id",
                        "scene_group",
                    )
                }
                for ep in episodes
                if ep["accepted"]
            },
        }
        stock.write(output / "manifest.json", {"source": source, "windows": windows})
        check = verify_loader(output, windows, args.validation)
        counts = Counter(
            (ep["object_id"], ep["posture"], ep["family"], bool(ep["accepted"]))
            for ep in episodes
        )
        coverage = [
            {
                "object_id": obj,
                "posture": pose,
                "family": family,
                "accepted": counts[obj, pose, family, True],
                "attempted": counts[obj, pose, family, True]
                + counts[obj, pose, family, False],
            }
            for obj, pose, family in sorted({key[:3] for key in counts})
        ]
        stock.write(
            output / "report.json",
            {
                "family": args.family,
                "seeds": args.seeds,
                "episodes": episodes,
                "pairs": pairs,
                "coverage": coverage,
                "accepted": sum(ep["accepted"] for ep in episodes),
                "windows": len(windows),
                "loader": check,
                "train_scene_groups": len({row["scene_group"] for row in windows}),
                "manifest_sha256": sha256(output / "manifest.json"),
                "mixed_held_out_goals": mixed.HELD_OUT_GOALS,
                "reserved_combination_seeds_unexecuted": [
                    mixed.RESERVED_COMBINATIONS.start,
                    mixed.RESERVED_COMBINATIONS.stop - 1,
                ],
            },
        )
        output.rename(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    for name in ("extern", "weights", "validation"):
        parser.add_argument("--" + name, type=Path)
    collect(parser.parse_args())
