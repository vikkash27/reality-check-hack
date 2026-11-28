"""Check exported student windows against the applied, replayed simulator trajectories."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


ROLES = ("wrist", "left", "right")


def verified_file(root, filename, expected):
    path = root / filename
    if path.parent != root or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"File/checksum mismatch: {filename}")
    return path


def verify_reset_pair(left, right):
    for key in ("physics", "current", "proprio"):
        if left["reset"][key] != right["reset"][key]:
            raise ValueError(f"Different starting {key}")
    if left["reset"]["instruction"] == right["reset"]["instruction"]:
        raise ValueError("Identical language")
    if not all(left["reset"]["goal"][r] != right["reset"]["goal"][r] for r in ROLES):
        raise ValueError("A goal camera has identical references")
    if left["goal_object"] == right["goal_object"] or left["goal_support"] == right["goal_support"]:
        raise ValueError("Duplicate manipulation target")
    for branch in (left, right):
        if (branch["split"], branch["catalog_split"], branch["scene_group"]) != (
            "train", "development", left["scene_group"]
        ):
            raise ValueError("Counterfactual siblings must share a development group")
        phys = branch["physical"]
        score = phys["world_score"]
        contact = phys["objects"][branch["goal_object"]]
        if not (branch["replayed"] and phys["success"] and phys["accepted"] and phys["released"]
                and score["success"] and score["decoys_clear"] and score["hold_steps"] >= 6
                and score["placed"] == score["total"] == 1 and contact["pad_contact_steps"] > 0
                and contact["max_contact_lift_m"] >= 0.035
                and branch["other_xy_error_m"] > branch["other_tolerance_m"]):
            raise ValueError("Incomplete physical evidence")


def verify(root):
    import numpy as np
    from training.transfer_data_audit import audit, digest

    manifest = root / "manifest.json"
    meta = json.loads(manifest.read_bytes())
    rows_by_parent = defaultdict(list)
    for row in meta["windows"]:
        rows_by_parent[row["parent"]].append(row)
    public_keys = {"state", "action", *("images." + r for r in ROLES),
                   *("images.goal_" + r for r in ROLES)}
    metrics = {}
    for branches in meta["source"]["attempts"]:
        if len(branches) != 2:
            raise ValueError("Missing sibling")
        if not all(b["physical"]["accepted"] for b in branches):
            if any(b["parent"] in rows_by_parent for b in branches):
                raise ValueError("Incomplete pair entered training windows")
            continue
        verify_reset_pair(*branches)
        targets = []
        for branch in branches:
            rows = rows_by_parent.pop(branch["parent"], [])
            if sum(r["frame"] == 0 for r in rows) != 1:
                raise ValueError("Missing or duplicated frame-zero window")
            path = verified_file(root, branch["trajectory"], branch["trajectory_sha256"])
            with np.load(path, allow_pickle=False) as trace:
                arm = np.diff(trace["target"], axis=0)
                applied = np.column_stack((arm, trace["command"][:, 6]))
                if not np.array_equal(applied, trace["action"]):
                    raise ValueError("Journal actions differ from applied target increments")
                if trace["state_hash"][0] != branch["reset"]["physics"]:
                    raise ValueError("Journal reset differs from the photographed state")
                targets.append(trace["target"])
                for row in rows:
                    if any(row[k] != branch[k] for k in ("split", "scene_group", "catalog_split", "seed")):
                        raise ValueError("Window belongs to the wrong scene or split")
                    if row["instruction"] != branch["reset"]["instruction"]:
                        raise ValueError("Incorrect language")
                    i = row["frame"]
                    with np.load(verified_file(root, row["file"], row["sha256"]), allow_pickle=False) as w:
                        if set(w.files) != public_keys:
                            raise ValueError("Unexpected student channels")
                        if not np.array_equal(w["action"], applied[i:i+16].astype("f4")):
                            raise ValueError("Action labels do not match applied trajectory")
                        if not np.array_equal(w["state"], trace["state"][i].astype("f4")):
                            raise ValueError("State is temporally misaligned")
                        for role in ROLES:
                            current, goal = w["images."+role], w["images.goal_"+role]
                            for view in (current, goal):
                                if view.shape != (1,3,108,192) or view.dtype != np.uint8:
                                    raise ValueError("Unexpected camera layout")
                            if digest(goal[0].transpose(1,2,0)) != branch["reset"]["goal"][role]:
                                raise ValueError("Goal reference differs from native pixels")
                            if i == 0 and digest(current[0].transpose(1,2,0)) != branch["reset"]["current"][role]:
                                raise ValueError("Frame-zero pixels differ from native reset")
        end = min(map(len, targets))
        distances = np.abs(targets[0][:end] - targets[1][:end])
        increments = np.abs(np.diff(targets[0][:17], axis=0) - np.diff(targets[1][:17], axis=0))
        if increments.max() <= 0.005:
            raise ValueError("Indistinguishable matched 16-step action chunks")
        metrics[branches[0]["scene_group"]] = dict(
            max_joint_step_difference_in_chunk_rad=float(increments.max()),
            max_target_difference_through_chunk_rad=float(distances[:17].max()),
            max_target_difference_through_shorter_trajectory_rad=float(distances.max()),
        )
    if rows_by_parent or not metrics:
        raise ValueError("Unaccounted parents or no accepted pairs")
    result = audit([manifest])
    if result["condition_pairs"]["both"]["distinct_action"] < len(metrics):
        raise ValueError("Missing cross-condition action evidence")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    print(json.dumps(verify(p.parse_args().dataset), indent=2))
