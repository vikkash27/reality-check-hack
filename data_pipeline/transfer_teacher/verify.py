"""Verify every FLUX window against its full trajectory and summarize accepted and excluded trials."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data_pipeline.transfer_teacher.capture import dump
from data_pipeline.transfer_teacher.freeze import validate_groups
from training.flux_goals import STREAMS
from training.playground_fit_data import HORIZON, sha256


def verify(root, trajectories):
    manifest = json.loads((root / "manifest.json").read_text())
    source = manifest["source"]
    episodes = source["episodes"]
    groups = validate_groups(episodes.values())
    by_parent = {p: [] for p in episodes}
    for row in manifest["windows"]:
        by_parent[row["parent"]].append(row)

    families = {}
    movement = Counter()
    max_lag = max_command = 0.0
    for parent, ep in episodes.items():
        directory = trajectories / parent
        path = directory / "trajectory.npz"
        if (
            sha256(path) != ep["trajectory_sha256"]
            or sha256(directory / "episode.json") != ep["journal_sha256"]
        ):
            raise ValueError(f"Changed episode {parent}")
        accepted = ep["physical"]["accepted"]
        rows = by_parent[parent]
        if bool(rows) != accepted or bool(ep["replayed"]) != accepted:
            raise ValueError(f"Unexpected successful/failed split for {parent}")
        report = families.setdefault(
            ep["family"],
            {
                "split": ep["split"],
                "accepted_seeds": [],
                "excluded_seeds": [],
                "windows": 0,
                "actions_in_accepted": 0,
            },
        )
        report["accepted_seeds" if accepted else "excluded_seeds"].append(ep["seed"])
        report["windows"] += len(rows)
        with np.load(path, allow_pickle=False) as tr:
            state, action, target, command = (tr[k] for k in ("state", "action", "target", "command"))
            n = ep["physical"]["steps"]
            expected_shapes = ((n + 1, 7), (n, 7), (n + 1, 6), (n, 7))
            if any(
                a.shape != s or not np.isfinite(a).all()
                for a, s in zip((state, action, target, command), expected_shapes, strict=True)
            ):
                raise ValueError(f"Invalid trajectory in {parent}")
            np.testing.assert_array_equal(np.diff(target, axis=0), action[:, :6])
            np.testing.assert_array_equal(command[:, -1], action[:, -1])
            if (
                np.abs(action[:, :6]).max() > 0.050001
                or np.any((action[:, 6] < 0) | (action[:, 6] > 1))
                or np.any((state[:, 6] < 0) | (state[:, 6] > 1))
            ):
                raise ValueError(f"Invalid state or command range in {parent}")
            if not accepted:
                continue
            report["actions_in_accepted"] += n
            max_lag = max(max_lag, float(abs(target - state[:, :6]).max()))
            max_command = max(max_command, float(abs(action[:, :6]).max()))
            movement["requested_changed_by_engine"] += int(
                np.sum(np.any(np.abs(command[:, :6] - action[:, :6]) > 1e-7, axis=1))
            )
            for row in rows:
                frame = row["frame"]
                artifact = root / row["file"]
                if sha256(artifact) != row["sha256"] or frame < 0 or frame + HORIZON > n:
                    raise ValueError(f"Invalid window {artifact}")
                with np.load(artifact, allow_pickle=False) as data:
                    if set(data.files) != {"state", "action", *STREAMS}:
                        raise ValueError("Unexpected learner fields")
                    np.testing.assert_array_equal(data["state"], state[frame].astype("f4"))
                    np.testing.assert_array_equal(
                        data["action"], action[frame : frame + HORIZON].astype("f4")
                    )
                    for key in STREAMS:
                        view = data[key]
                        if view.dtype != np.uint8 or view.shape != (1, 3, 108, 192) or np.ptp(view) < 8:
                            raise ValueError(f"Invalid camera {key} in {artifact}")
    # A portable content ID for reproduced labels, images and trajectory arrays.
    # JSON audit metadata can have a different key order in another worker process.
    leaves = sorted((row["file"], row["sha256"]) for row in manifest["windows"])
    leaves.extend(sorted((key, ep["trajectory_sha256"]) for key, ep in episodes.items()))
    content = hashlib.sha256(json.dumps(leaves, separators=(",", ":")).encode()).hexdigest()
    return {
        "manifest_sha256": sha256(root / "manifest.json"),
        "window_and_trajectory_sha256": content,
        "windows": source["window_counts"],
        "parents_attempted": len(episodes),
        "parents_accepted": sum(ep["replayed"] for ep in episodes.values()),
        "families": families,
        "objects_by_split": groups["object_id"],
        "max_measured_to_target_joint_gap_rad": max_lag,
        "max_abs_applied_joint_rad": max_command,
        **movement,
        "runtime": source["runtime"],
        "source_sha256": source["source_sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    report = verify(args.dataset, args.episodes)
    dump(args.report, report)
    print(report["parents_accepted"], "accepted parents;", report["windows"])
