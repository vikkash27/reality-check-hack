"""Publish an immutable FLUX manifest from completed, replay-verified transfer-world trials."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from data_pipeline.transfer_teacher.capture import dump
from training.flux_goals import GOALS
from training.playground_fit_data import CAMERAS, HORIZON, check_groups, sha256


def validate_groups(episodes):
    splits = {k: {} for k in ("parent", "family", "object_id", "scene_group")}
    for ep in episodes:
        split = ep["split"]
        if (ep["catalog_split"], split) not in {("development", "train"), ("validation", "validation")}:
            raise ValueError("Reserved or incorrect catalog split")
        for key, assignments in splits.items():
            if assignments.setdefault(ep[key], split) != split:
                raise ValueError(f"{key} seen in two splits: {ep[key]}")
    return splits


def freeze(roots, output, selection=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    windows, evidence, seen, attempts = [], {}, set(), []
    provenance = None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "windows"
        stage.mkdir()
        for path in sorted(p for root in roots for p in root.glob("*/episode.json")):
            row = json.loads(path.read_text())
            ep, physical = row["episode"], row["physical"]
            parent = ep["parent"]
            if selection is not None and parent not in selection:
                continue
            if parent in seen:
                raise ValueError(f"Duplicate parent: {parent}")
            identity = {key: row[key] for key in ("runtime", "source_sha256")}
            if provenance is not None and identity != provenance:
                raise ValueError("Cannot combine different capture runtimes or source revisions")
            provenance = identity
            seen.add(parent)
            attempts.append(ep)
            evidence[parent] = dict(
                **ep,
                physical=physical,
                replayed=row["replayed"],
                journal_sha256=sha256(path),
                trajectory_sha256=row["trajectory_sha256"],
            )
            if not physical["accepted"]:
                if row["windows"]:
                    raise ValueError("Failed trajectory contains imitation windows")
                continue
            if not (
                row["replayed"]
                and physical["released"]
                and physical["success"]
                and row["windows"]
                and physical["objects"]
                and all(
                    o["pad_contact_steps"] > 0 and o["max_contact_lift_m"] >= 0.035
                    for o in physical["objects"].values()
                )
            ):
                raise ValueError(f"Incomplete physical evidence for {parent}")
            if sha256(path.parent / "trajectory.npz") != row["trajectory_sha256"]:
                raise ValueError("Trajectory checksum mismatch")
            for w in row["windows"]:
                src = path.parent / w["file"]
                dst = stage / w["file"]
                if (
                    any(w[k] != v for k, v in ep.items())
                    or src.parent != path.parent
                    or dst.exists()
                    or not src.is_file()
                    or sha256(src) != w["sha256"]
                ):
                    raise ValueError(f"Invalid window in {parent}")
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
                windows.append(w)
        if selection is not None and selection != seen:
            raise ValueError(f"Missing selected parents: {selection - seen}")
        validate_groups(attempts)
        check_groups(windows)
        source = {
            "episodes": evidence,
            **provenance,
            "horizon": HORIZON,
            "camera_order": list(CAMERAS + GOALS),
            "fps": 20,
            "alignment": "measured state and current images at t; applied qtarget[t+1]-qtarget[t], absolute opening",
            "goal_source": "same scene, separate goal-reference MjData",
            "render_hw": [108, 192],
            "window_counts": dict(Counter(w["split"] for w in windows)),
        }
        dump(stage / "manifest.json", {"windows": windows, "source": source})
        stage.rename(output)
    return source


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include", nargs="+")
    args = p.parse_args()
    print(freeze(args.episodes, args.out, set(args.include) if args.include else None)["window_counts"])
