"""Audit independent resets, paired perturbations, outcome admission and sealed membership."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .protocol import FIXTURE, TEACHER, cases


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def summary(root):
    docs = [
        json.loads(p.read_text()) for p in sorted(root.glob("shard-*/offline.json"))
    ]
    eps = [ep for doc in docs for ep in doc]
    expected = {
        (c["parent"], c["variant"])
        for arm in ("train", "validation")
        for c in cases(arm)
    }
    frozen = {c["seed"] for c in cases("sealed")}
    if (
        len(eps) != len(expected)
        or {(ep["parent"], ep["variant"]) for ep in eps} != expected
    ):
        raise ValueError("Incomplete or repeated episode ledger")
    if frozen & {ep["seed"] for ep in eps}:
        raise ValueError("Sealed reset in trainer ledger")
    clean = {ep["parent"]: ep for ep in eps if ep["variant"] == "clean"}
    hashes = [ep["initial_hash"] for ep in eps if ep["steps"]]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate initial physics state")
    groups = defaultdict(Counter)
    outcomes = defaultdict(Counter)
    rooms = Counter()
    postures = defaultdict(Counter)
    clutter = Counter()
    failures = Counter()
    route_windows = defaultdict(Counter)
    visual = defaultdict(set)
    pair_counts = Counter()
    largest_delta = 0
    for ep in eps:
        cat = ep["split"] + "/" + ep["variant"]
        g = groups[cat]
        g["scheduled"] += 1
        if not ep["steps"]:
            failures[ep["rejection"]] += 1
            continue
        if (
            not ep["replayed"]
            or ep["teacher"] != TEACHER
            or bool(ep["windows"]) != bool(ep["success"])
        ):
            raise ValueError("Ineligible trajectory admission")
        scene = ep["scene"]
        variation = scene["variation"]
        successful = int(ep["success"])
        g.update(
            resets=1,
            success=successful,
            windows=ep["windows"],
            steps=ep["steps"],
            protective_stops=int(bool(ep["protective_stop"])),
        )
        if not ep["success"]:
            why = ep["rejection"]
            failures[
                why
                if isinstance(why, str)
                else str(why.get("kind", why.get("reason", "protective_stop")))
            ] += 1
        subtype = (
            "fixture"
            if ep["task"] == FIXTURE
            else scene["goals"][0]["part"] + "_to_tray"
        )
        if ep["variant"] == "clean" and ep["split"] == "train":
            outcomes[subtype].update(
                parents=1, success=successful, windows=ep["windows"]
            )
            rooms[ep["room"]] += 1
            clutter[str(len(scene["clutter"]))] += 1
            for goal in scene["goals"]:
                p = scene["parts"][goal["part"]]
                label = f"{subtype}/{p['asset']}/{p['posture']}"
                postures[label].update(
                    parents=1, success=successful, windows=ep["windows"]
                )
            for k in ("fixture", "light_dir", "light_scale", "camera_offset"):
                visual[k].add(digest(variation[k]))
            visual["fixture_yaw_rad"].add(variation["fixture"]["yaw"])
        if ep["variant"] == "shift":
            original = clean[ep["parent"]]
            ov = original["scene"]["variation"]
            for k in (
                "room",
                "instruction",
                "camera_offset",
                "light_dir",
                "light_scale",
                "ambient_scale",
            ):
                if ov[k] != variation[k]:
                    raise ValueError(f"Sibling changed {k}")
            displacement = np.array([ep["dx_m"], 0, 0])
            errors = []
            for name, v in scene["parts"].items():
                delta = np.asarray(v["xyz"]) - original["scene"]["parts"][name]["xyz"]
                errors.append(float(np.linalg.norm(delta - displacement)))
            largest_delta = max(largest_delta, *errors)
            pair_counts["physical_pairs"] += 1
            pair_counts["both_succeeded"] += int(original["success"] and ep["success"])
            pair_counts["clean_only"] += int(original["success"] and not ep["success"])
            pair_counts["shift_only"] += int(not original["success"] and ep["success"])
            if original["success"] and ep["success"]:
                a = root / "episodes" / f"{ep['seed']}-clean" / "trajectory.npz"
                b = root / "episodes" / f"{ep['seed']}-shift" / "trajectory.npz"
                with np.load(a) as left, np.load(b) as right:
                    # Compare at common issued step zero, before feedback histories diverge.
                    gap = np.max(
                        np.abs(left["action"][:16, :6] - right["action"][:16, :6])
                    )
                    pair_counts["first16_different"] += int(gap > 1e-7)
        if ep["windows"]:
            route_windows[cat][subtype] += ep["windows"]
    yaw = visual.pop("fixture_yaw_rad")
    return {
        "arms": groups,
        "train_clean_subtypes": outcomes,
        "train_clean_goal_postures": postures,
        "train_clean_rooms": rooms,
        "train_clean_active_clutter": clutter,
        "train_clean_unique_variation": {k: len(v) for k, v in visual.items()},
        "train_clean_fixture_yaw_deg": [
            float(np.degrees(min(yaw))),
            float(np.degrees(max(yaw))),
        ],
        "windows_by_subtype": route_windows,
        "failure_reasons_all": failures,
        "paired_corrections": pair_counts,
        "max_settled_translation_residual_m": largest_delta,
        "unique_physics_resets": len(hashes),
        "sealed_parents_reserved": len(frozen),
        "sealed_episodes_executed": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summary(args.root), indent=2, allow_nan=False))
