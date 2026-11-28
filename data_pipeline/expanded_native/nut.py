"""Train-only paired nut demonstrations from the pinned native RGB teacher.

Run each pair in a dedicated process because the participant imports modules by
their original names. Existing capture and replay writers retain full wire
observations, journals, physical checks and action alignment.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.nut_teacher import capture, replay
from data_pipeline.nut_teacher.common import (
    BACKBONE,
    PACK,
    ROLES,
    SIZES,
    TEACHER,
    dump,
    sha,
)
from data_pipeline.nut_teacher.panel import identities
from data_pipeline.sim import engine
from data_pipeline.sim.seeds import check_seed

SEEDS = range(21860200, 21860264)
MODULE_BLOBS = {
    "scenes": "6c9fb484ac104cc77bec9ea575c0a2cc1144ff00",
    "readout": "1f3e0bac2f83079bc9573ecf150647731397f3a7",
}
PARTICIPANT_DIGEST = "6810f888574e497e7ad80543f9bdb497c94349560b2440af242a36aacd958fd0"
MIN_BILATERAL_LIFT_M = 0.025
MAX_NON_TARGET_DISPLACEMENT_M = 0.004


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def external(extern, name):
    """Check exported source without requiring a Git checkout in a cloud worker."""
    path = Path(extern) / "training/nut_perception" / f"{name}.py"
    if blob(path.read_bytes()) != MODULE_BLOBS[name]:
        raise ValueError(f"Pinned nut teacher source differs: {name}")
    spec = importlib.util.spec_from_file_location(f"expanded_nut_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_participant(extern):
    source = Path(extern).resolve() / "participant"
    files = {
        str(p.relative_to(source)): blob(p.read_bytes()) for p in source.rglob("*.py")
    }
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != PARTICIPANT_DIGEST:
        raise ValueError("Pinned participant Python source differs")
    return source


def build_panel(extern, exclusion_paths=(), seeds=SEEDS):
    """Freeze new training specs after checking explicit prior identity ledgers."""
    scenes = external(extern, "scenes")
    excluded_seeds, resets, sources = set(), set(), {}
    for raw in exclusion_paths:
        path = Path(raw)
        value = json.loads(path.read_text())
        identities(value, excluded_seeds, resets)
        # The scale-public index stores its immutable membership under this key.
        excluded_seeds.update(value.get("selected_train_seeds", []))
        resets.update(value.get("excluded_reset_hashes", []))
        excluded_seeds.update(value.get("excluded_seed_ids", []))
        sources[str(path)] = sha(path)
    selected = list(seeds)
    if len(selected) != len(set(selected)) or not selected:
        raise ValueError("Choose distinct nonempty training seeds")
    if not set(selected) <= set(SEEDS) or set(selected) & excluded_seeds:
        raise ValueError(
            "Nut seeds outside the assigned new training range or previously used"
        )
    cases = []
    for seed in selected:
        check_seed(seed)
        cases.append(
            {
                "seed": seed,
                "split": "train",
                "room": scenes.room(seed),
                "specs": {str(size): scenes.description(seed, size) for size in SIZES},
            }
        )
    return {
        "version": "expanded-native-nut-v1",
        "teacher": TEACHER,
        "participant": BACKBONE,
        "pack": PACK,
        "cases": cases,
        "exclusion_sources": sources,
        "excluded_seed_ids": sorted(excluded_seeds),
        "excluded_reset_hashes": sorted(resets),
    }


class NutPhysicalWitness:
    """Record native pad contact and every part's motion after each control step."""

    def __init__(self, env, size):
        from data_pipeline.expanded_native.collect import Witness

        self.native = Witness(env)
        self.target = f"m{size}"
        self.names = sorted(env.part_body)
        self.target_index = self.names.index(self.target)
        self.initial = np.array([env.part_pose(name)[0] for name in self.names])
        self.steps, self.positions, self.bilateral = [], [], []

    def observe(self, env):
        self.steps.append(env.step_count)
        self.positions.append(np.array([env.part_pose(name)[0] for name in self.names]))
        pads = self.native.observe(env)
        self.bilateral.append(len(pads.get(self.target, ())) == 2)

    def arrays(self):
        return {
            "steps": np.asarray(self.steps, dtype=np.int64),
            "part_names": np.asarray(self.names),
            "initial_xyz": self.initial,
            "part_xyz": np.asarray(self.positions, dtype=np.float64),
            "target_bilateral_pad_contact": np.asarray(self.bilateral, dtype=np.bool_),
        }

    def summary(self):
        positions = np.asarray(self.positions)
        lift = positions[:, self.target_index, 2] - self.initial[self.target_index, 2]
        bilateral = np.asarray(self.bilateral, dtype=bool)
        drift = np.linalg.norm(positions - self.initial, axis=2).max(axis=0)
        non_target = {
            name: float(drift[i])
            for i, name in enumerate(self.names)
            if name != self.target
        }
        confirmed = bilateral & (lift >= MIN_BILATERAL_LIFT_M)
        return {
            "bilateral_contact_steps": int(bilateral.sum()),
            "bilateral_lift_steps": np.asarray(self.steps)[confirmed].tolist(),
            "max_bilateral_lift_m": float(lift[bilateral].max())
            if bilateral.any()
            else 0.0,
            "max_non_target_displacement_m": non_target,
            "minimum_bilateral_lift_m": MIN_BILATERAL_LIFT_M,
            "non_target_displacement_limit_m": MAX_NON_TARGET_DISPLACEMENT_M,
        }


def physical_rejection(summary):
    if summary["max_bilateral_lift_m"] < MIN_BILATERAL_LIFT_M:
        return "no_native_bilateral_pad_contact_at_25mm_lift"
    if (
        max(summary["max_non_target_displacement_m"].values(), default=0)
        > MAX_NON_TARGET_DISPLACEMENT_M
    ):
        return "non_target_moved_more_than_4mm"
    return None


def instrument_environment(factory, tracked):
    """Observe native safety and contacts while retaining engine enforcement."""

    def create(*args, **kwargs):
        env, raw = factory(*args, **kwargs)
        witness = NutPhysicalWitness(env, args[2])
        original_step = env.step

        def step(action):
            result = original_step(action)
            witness.observe(env)
            return result

        env.step = step
        env._expanded_nut_witness = witness
        tracked.append((env, witness.native.peak, dict(witness.native.safety_limits)))
        return env, raw

    return create


def safety_record(tracked):
    env, peak, limits = tracked[-1]
    substep = {key: float(value) for key, value in zip(limits, peak)}
    means = {key: float(value) for key, value in env.safety_peaks.items()}
    finite = all(np.isfinite(value) for value in [*substep.values(), *means.values()])
    safe = finite and all(substep[key] <= limit for key, limit in limits.items())
    return {
        "passed": bool(safe and not env.protective_stop),
        "control_step_mean_peaks": means,
        "physics_substep_peaks": substep,
        "limits": limits,
        "protective_stop": env.protective_stop,
    }


def collect_pair(case, *, extern, output, reserved=()):
    """Execute and replay both requests, then atomically publish one train shard.

    Returns a compact receipt. Combine ``output/windows`` with existing frozen
    validation examples for a trainer read. Failed episodes retain their
    journals and diagnostics and supply zero windows.
    """
    import cv2

    output, extern = Path(output), Path(extern)
    if case["seed"] not in SEEDS or case.get("split") != "train":
        raise ValueError("Expected an assigned train-only nut case")
    if (output / "windows").exists():
        raise FileExistsError(output / "windows")
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    source = check_participant(extern)
    sys.path.insert(0, str(source))
    import kit_choice
    from transfer_dispatch.policy import TransferDispatchPolicy

    if Path(kit_choice.__file__).resolve().parent != source:
        raise ValueError("Participant imports must run in an isolated process")
    eng = engine.load()
    runtime = engine.provenance(eng)
    if runtime["bundle_published_from"] != PACK:
        raise ValueError("Expected participant pack 60b22ac")
    output.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": "expanded-native-nut-strict-v2",
        "case": case,
        "teacher": TEACHER,
        "participant": BACKBONE,
        "runtime": runtime,
        "weights": {
            p.name: sha(p)
            for p in sorted(Path(os.environ["RC_WEIGHTS_DIR"]).iterdir())
            if p.is_file()
        },
        "collector_sha256": sha(Path(__file__)),
        "reserved_reset_count": len(set(reserved)),
        "reserved_resets_sha256": hashlib.sha256(
            json.dumps(sorted(set(reserved))).encode()
        ).hexdigest(),
    }
    identity_path = output / "capture.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Existing collection identity differs")
    dump(identity_path, identity)
    original_callback = kit_choice.nut_placement
    original_new_env = capture.new_env
    try:
        external(extern, "readout").install("rgb")
        for size in SIZES:
            folder = output / "episodes" / str(case["seed"]) / str(size)
            folder.mkdir(parents=True, exist_ok=True)
            existing = folder / "episode.json"
            if existing.exists() and "native_physical_witness" in json.loads(
                existing.read_text()
            ):
                continue
            tracked = []
            capture.new_env = instrument_environment(original_new_env, tracked)
            policy = TransferDispatchPolicy()
            policy.load()
            capture.run_case(case, size, folder, eng, policy, set(reserved))
            path = folder / "episode.json"
            meta = json.loads(path.read_text())
            meta["safety"] = safety_record(tracked)
            witness = tracked[-1][0]._expanded_nut_witness
            witness_path = folder / "physical-witness.npz"
            np.savez_compressed(witness_path, **witness.arrays())
            meta["native_physical_witness"] = witness.summary()
            meta["physical_witness_sha256"] = sha(witness_path)
            dump(path, meta)
    finally:
        kit_choice.nut_placement = original_callback
        capture.new_env = original_new_env

    original_replay_env = replay.new_env
    episodes, rows = [], []
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "windows"
        stage.mkdir()
        try:
            for size in SIZES:
                tracked = []
                replay.new_env = instrument_environment(original_replay_env, tracked)
                meta, windows = replay.replay_one(
                    case, size, output, stage, eng, set(reserved)
                )
                safety = safety_record(tracked)
                if safety != meta["safety"]:
                    raise ValueError("Replayed safety samples differ")
                witness = tracked[-1][0]._expanded_nut_witness
                witness_path = (
                    output
                    / "episodes"
                    / str(case["seed"])
                    / str(size)
                    / "physical-witness.npz"
                )
                if sha(witness_path) != meta["physical_witness_sha256"]:
                    raise ValueError("Changed native contact/motion witness")
                with np.load(witness_path, allow_pickle=False) as original:
                    for name, value in witness.arrays().items():
                        np.testing.assert_array_equal(value, original[name])
                if witness.summary() != meta["native_physical_witness"]:
                    raise ValueError("Replayed native contact/motion witness differs")
                meta["native_physical_witness"]["replayed"] = True
                rejection = physical_rejection(meta["native_physical_witness"])
                if not safety["passed"]:
                    rejection = "native safety peak exceeded"
                if rejection:
                    for row in windows:
                        (stage / row["file"]).unlink()
                    windows = []
                    meta.update(admitted=False, windows=0, failure=rejection)
                parent = f"expanded-native-nut:{case['seed']}"
                for row in windows:
                    row.update(
                        parent=parent, scene_group=parent, panel="expanded_native_train"
                    )
                episodes.append(meta)
                rows.extend(windows)
        finally:
            replay.new_env = original_replay_env
        replay.verify_pair(*episodes)
        actions = []
        for size in SIZES:
            with np.load(
                output / "episodes" / str(case["seed"]) / str(size) / "trajectory.npz"
            ) as journal:
                actions.append(journal["action"].copy())
        common = min(map(len, actions))
        different = bool(np.any(actions[0][:common] != actions[1][:common]))
        paired_success = all(meta["admitted"] for meta in episodes)
        if paired_success and not different:
            raise ValueError(
                "Successful opposed tasks have identical action trajectories"
            )
        source_info = dict(
            identity,
            episodes=episodes,
            camera_order=ROLES,
            action_convention="applied commanded-target increments radians and absolute aperture",
            hz=20,
            horizon=16,
            paired_success=paired_success,
            opposed_actions_differ=different,
        )
        dump(stage / "manifest.json", {"source": source_info, "windows": rows})
        stage.rename(output / "windows")
    receipt = {
        "seed": case["seed"],
        "attempted": 2,
        "admitted": sum(meta["admitted"] for meta in episodes),
        "windows": len(rows),
        "paired_success": paired_success,
        "opposed_actions_differ": different,
        "manifest": str(output / "windows/manifest.json"),
        "manifest_sha256": sha(output / "windows/manifest.json"),
        "episodes": episodes,
    }
    dump(output / "receipt.json", receipt)
    return receipt


def collect_shard(args, output):
    """Adapt replayed pairs to the shared flat, cross-loader shard schema."""
    from data_pipeline.expanded_native.collect import json_digest

    output = Path(output)
    extern = args.extern or os.environ.get("EXPANDED_NATIVE_EXTERN")
    if extern is None:
        raise ValueError("Nut collection requires --extern or EXPANDED_NATIVE_EXTERN")
    if args.weights is not None:
        os.environ["RC_WEIGHTS_DIR"] = str(args.weights)
    frozen = Path(capture.__file__).resolve().parent / "evidence/panel.json"
    panel = build_panel(extern, [frozen], args.seeds)
    dump(output / "nut-panel.json", panel)
    episodes, windows, pairs = [], [], []
    for case in panel["cases"]:
        seed = case["seed"]
        pair_root = output / "nut-pairs" / str(seed)
        receipt = collect_pair(
            case,
            extern=extern,
            output=pair_root,
            reserved=panel["excluded_reset_hashes"],
        )
        manifest = json.loads((pair_root / "windows/manifest.json").read_text())
        branches, actions = [], []
        group = f"expanded-native-nut-{seed}"
        for meta in receipt["episodes"]:
            size = meta["size"]
            target = f"m{size}"
            parent = f"{group}-{target}"
            provenance = {
                "parent": parent,
                "scene_group": group,
                "seed": seed,
                "room": case["room"],
                "split": "train",
                "catalog_split": "development",
                "panel": "expanded_native_train",
                "family": "nut_size_selection",
                "task": "nut_size_selection",
                "object_id": f"nut_m{size}",
                "target": target,
                "seat": f"hex_m{size}",
                "instruction": meta["instruction"],
                "posture": "flat"
                if meta["settled_postures"][target] == "lying"
                else "edge_or_tilted",
                "variant": target,
            }
            branch_windows = [
                row for row in manifest["windows"] if row["variant"] == target
            ]
            for row in branch_windows:
                original = pair_root / "windows" / row["file"]
                row.update(provenance)
                row["file"] = f"{parent}-{row['frame']:04}.npz"
                original.rename(output / row["file"])
                windows.append(row)
            trajectory = (
                pair_root / "episodes" / str(seed) / str(size) / "trajectory.npz"
            )
            with np.load(trajectory, allow_pickle=False) as journal:
                actions.append(journal["action"].copy())
            initial = meta["initial"]
            entry = {
                **meta,
                **provenance,
                "accepted": meta["admitted"],
                "rejection": meta["failure"],
                "native_success": meta["success"],
                "initial_hash": initial["physics"],
                "protective_stop": meta["stop"],
                "hold_steps": meta["hold"],
                "safety_peaks": meta["safety"]["control_step_mean_peaks"],
                "substep_peaks": meta["safety"]["physics_substep_peaks"],
                "physical": {
                    "accepted": meta["admitted"],
                    "released": meta["released"],
                },
                "trajectory": str(trajectory.relative_to(output)),
                "reset_views": {
                    "current": initial["images"],
                    "goals": initial["goal"],
                    "proprio": json_digest(initial["proprio"]),
                    "instruction": meta["instruction"],
                },
                "windows": len(branch_windows),
                "retry_start": None,
            }
            dump(trajectory.parent / "episode.json", entry)
            branches.append(entry)
            episodes.append(entry)
        if receipt["paired_success"]:
            common = min(map(len, actions))
            joint_gap = float(
                np.abs(actions[0][:common, :6] - actions[1][:common, :6]).max()
            )
            if joint_gap < 0.005:
                raise ValueError(
                    "Opposed nut requests lack different physical commands"
                )
            pairs.append(
                {
                    "scene_group": group,
                    "branches": [branch["parent"] for branch in branches],
                    "different_goal_cameras": list(ROLES),
                    "max_joint_difference_rad": joint_gap,
                    "frame_zero_window_pair": all(
                        any(
                            row["parent"] == branch["parent"] and row["frame"] == 0
                            for row in windows
                        )
                        for branch in branches
                    ),
                }
            )
        receipt["source_window_manifest_sha256"] = receipt.pop("manifest_sha256")
        receipt.pop("manifest")
        receipt["published_window_files"] = [
            row["file"] for row in windows if row["scene_group"] == group
        ]
        dump(pair_root / "receipt.json", receipt)
        (pair_root / "windows/manifest.json").unlink()
        (pair_root / "windows").rmdir()
    return episodes, windows, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extern", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--exclude", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    panel = build_panel(args.extern, args.exclude, args.seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / "panel.json", panel)
    for case in panel["cases"]:
        receipt = collect_pair(
            case,
            extern=args.extern,
            output=args.output / str(case["seed"]),
            reserved=panel["excluded_reset_hashes"],
        )
        print(
            json.dumps({k: v for k, v in receipt.items() if k != "episodes"}),
            flush=True,
        )


if __name__ == "__main__":
    main()
