"""Capture a goal-conditioned fork of a development colour-sorting scene."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np

from data_pipeline.sim.engine import provenance
from data_pipeline.sim.seeds import check_seed
from data_pipeline.transfer_teacher import capture
from data_pipeline.transfer_world import TransferWorld
from data_pipeline.transfer_world.catalog import VERSION, cases
from data_pipeline.transfer_world.world import CAMERAS, HOLD
from training.playground_fit_data import sha256
from training.transfer_data_audit import audit, digest


def catalog_case(seed):
    # This collector shares the teacher's predeclared development split.
    result = next((c for c in cases() if c.family == "color_sort" and c.seed == seed), None)
    if result is None or result.split != "development" or not result.feasible or seed % 100 >= 12:
        raise ValueError(f"Outside the development colour-sort collection bank: {seed}")
    check_seed(seed)
    return result


def select_goal(world, index):
    # Native geometry was already built from the full catalogue. Only the reference
    # and scorer change. Reset constructs goal_data from the undisturbed live scene.
    scene = world._scene
    goal = scene.goals[index]
    item = next(item for item in scene.items if item.name == goal.object)
    world._scene = replace(scene, goals=[goal], instruction=(
        f"Place only the {item.color} {item.shape} into the {item.color} bin."
    ))
    return goal, scene.goals[1 - index]


def fingerprint(world):
    obs = world.observe()
    return {
        "current": {c: digest(obs["images"][c]) for c in CAMERAS},
        "goal": {c: digest(obs["goal"][c]) for c in CAMERAS},
        "proprio": hashlib.sha256(json.dumps(obs["proprio"], sort_keys=True).encode()).hexdigest(),
        "physics": capture.state_hash(world),
        "instruction": obs["instruction"],
    }


def verify_pair(branches):
    if len(branches) != 2:
        raise ValueError("Expected exactly two branches")
    left, right = branches
    for key in ("current", "proprio", "physics"):
        if left["reset"][key] != right["reset"][key]:
            raise ValueError(f"Initial {key} differs")
    if left["reset"]["instruction"] == right["reset"]["instruction"]:
        raise ValueError("Identical instructions")
    if not all(left["reset"]["goal"][c] != right["reset"]["goal"][c] for c in CAMERAS):
        raise ValueError("Missing goal-view difference")
    if left["goal_object"] == right["goal_object"] or left["goal_support"] == right["goal_support"]:
        raise ValueError("Both forks request the same object or support")
    for branch in branches:
        score = branch["physical"]["world_score"]
        if not (branch["physical"]["accepted"] and branch["replayed"] and score["success"]
                and score["hold_steps"] >= HOLD and score["decoys_clear"] and score["placed"] == 1
                and branch["other_xy_error_m"] > branch["other_tolerance_m"]):
            raise ValueError("Missing independent physical completion evidence")
        if branch["scene_group"] != left["scene_group"] or branch["split"] != "train":
            raise ValueError("Noncanonical split or scene group")


def collect(output, seeds, engine_dir, max_steps):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        attempts, windows = [], []
        source = capture.source_hashes()
        source["collector"] = sha256(Path(__file__))
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
        runtime = None
        for seed in seeds:
            case = catalog_case(seed)
            branches, pair_windows = [], []
            for index in (0, 1):
                with closing(TransferWorld(case, engine_dir, width=192, height=108)) as world:
                    if runtime is None:
                        runtime = provenance(world.eng)
                        runtime.pop("engine_dir", None)
                    goal, other = select_goal(world, index)
                    world.reset()
                    reset = fingerprint(world)
                    outcome, trace = capture.trial(world, world.mj, max_steps)
                    if trace["state_hash"][0] != reset["physics"]:
                        raise ValueError("Initial photographed state differs from trial")
                    meta = dict(parent=f"cf-{case.case_id}-{goal.object}", scene_group=case.case_id,
                                split="train", catalog_split=case.split, seed=seed, family=case.family,
                                task=case.family, object_id=case.shape, panel="train")
                    branch = dict(**meta, reset=reset, physical=outcome, replayed=False,
                                  goal_object=goal.object, goal_support=goal.support,
                                  other_xy_error_m=float(np.linalg.norm(
                                      world.data.body(other.object).xpos[:2] - other.target[:2])),
                                  other_tolerance_m=other.tolerance)
                    trace_file = meta["parent"] + "-trajectory.npz"
                    np.savez_compressed(stage / trace_file, **trace)
                    branch.update(trajectory=trace_file, trajectory_sha256=sha256(stage / trace_file))
                    if outcome["accepted"]:
                        pair_windows.extend(capture.replay(world, trace, stage, meta))
                        branch["replayed"] = True
                    branches.append(branch)
                    print(seed, index, outcome["accepted"], outcome["steps"], flush=True)
            attempts.append(branches)
            if all(b["physical"]["accepted"] for b in branches):
                verify_pair(branches)
                windows.extend(pair_windows)
            else:
                for row in pair_windows:
                    (stage / row["file"]).unlink()
        capture.dump(stage / "manifest.json", dict(windows=windows, source=dict(
            canonical_split="development/train", world_version=VERSION, code_revision=git_rev,
            source_sha256=source, runtime=runtime, attempts=attempts, horizon=16, fps=20,
            render_hw=[108, 192], goal_source="separate native MjData single-object reference")))
        report = audit([stage / "manifest.json"])
        report["sources"][0]["manifest"] = "manifest.json"
        if not windows or any(v["cross_split"] for v in report["split_overlap"].values()):
            raise ValueError("No valid pairs or split leakage")
        expected = {row["scene_group"] for row in windows}
        reset_rows = [row for row in windows if row["frame"] == 0]
        contrasts = {}
        for group in sorted(expected):
            siblings = [row for row in reset_rows if row["scene_group"] == group]
            if len(siblings) != 2:
                raise ValueError(f"Missing paired frame-zero windows for {group}")
            with np.load(stage / siblings[0]["file"]) as a, np.load(stage / siblings[1]["file"]) as b:
                if not all(np.array_equal(a["images."+c], b["images."+c]) for c in CAMERAS):
                    raise ValueError("Serialized current observations differ")
                if not np.array_equal(a["state"], b["state"]):
                    raise ValueError("Serialized proprioception differs")
                for c in CAMERAS:
                    if np.array_equal(a["images.goal_"+c], b["images.goal_"+c]):
                        raise ValueError(f"Serialized {c} goals match")
                gap = np.abs(a["action"][:,:6] - b["action"][:,:6])
                if gap.max() <= 0.005:
                    raise ValueError(f"Frame-zero applied arm labels too similar in {group}")
                contrasts[group] = dict(max_joint_step_difference_rad=float(gap.max()),
                                        first_joint_step_difference_rad=float(gap[0].max()),
                                        frames=[r["file"] for r in siblings])
        if report["condition_pairs"]["both"]["distinct_action"] < len(contrasts):
            raise ValueError("Dataset audit missed an independently verified contrast")
        report["reset_contrasts"] = contrasts
        capture.dump(stage / "audit.json", report)
        os.rename(stage, output)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[60300])
    p.add_argument("--engine-dir", type=Path)
    p.add_argument("--max-steps", type=int, default=450)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Duplicate seeds")
    collect(args.output, args.seeds, args.engine_dir, args.max_steps)
