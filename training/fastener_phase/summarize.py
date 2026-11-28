"""Report parent-balanced imitation separately from matched physics and the first divergence."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from training.fastener_phase.prepare import TRAIN, VALID


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def divergence(reference, student):
    n = min(len(reference), len(student))

    def array(rows, k):
        return np.asarray([r[k] for r in rows[:n]])

    action_a, action_b = [array(rows, "applied") for rows in (reference, student)]
    target_error = np.abs(array(reference, "target") - array(student, "target")).max(
        axis=1
    )
    pose_error = np.linalg.norm(
        array(reference, "part_xyz") - array(student, "part_xyz"), axis=1
    )
    joint_error = np.abs(array(reference, "joint") - array(student, "joint")).max(
        axis=1
    )
    return dict(
        compared=n,
        first_applied_delta_difference_gt_0p0001_rad=first(
            np.abs(action_a[:, :6] - action_b[:, :6]).max(1) > 0.0001
        ),
        first_grip_difference_gt_half=first(
            np.abs(action_a[:, 6] - action_b[:, 6]) > 0.5
        ),
        first_target_difference_gt_0p01_rad=first(target_error > 0.01),
        first_measured_joint_difference_gt_0p01_rad=first(joint_error > 0.01),
        first_part_difference_gt_2mm=first(pose_error > 0.002),
        max_joint_difference_rad=float(joint_error.max()),
        max_part_difference_m=float(pose_error.max()),
    )


def analyze(path):
    commands = json.loads((path / "commands.json").read_text())
    episodes = json.loads((path / "episodes.json").read_text())
    result = {"validation": {}, "physics": {}, "divergence": {}}
    for mode in ["flux", "state", "hold"]:
        parents = []
        for seed in VALID:
            all_rows = [r for r in commands if r["seed"] == seed]
            rows = [
                r
                for r in all_rows
                if len({m["rows"] for m in r["metrics"].values()}) == 1
            ]
            moving = [
                r["metrics"][mode]
                for r in rows
                if r["metrics"][mode]["teacher_norm_rad"] > 0.005
            ]
            norm = [m["predicted_norm_rad"] / m["teacher_norm_rad"] for m in moving]
            cos = [
                m["direction_cosine"] if m["direction_cosine"] is not None else 0.0
                for m in moving
            ]
            parents.append(
                dict(
                    seed=seed,
                    windows=len(rows),
                    excluded_partial_windows=len(all_rows) - len(rows),
                    moving=len(moving),
                    moving_cosine=float(np.mean(cos)),
                    moving_norm_ratio=float(np.mean(norm)),
                    moving_joint_mae_rad=float(
                        np.mean([m["joint_mae_rad"] for m in moving])
                    ),
                    joint_mae_rad=float(
                        np.mean([r["metrics"][mode]["joint_mae_rad"] for r in rows])
                    ),
                    gripper_mae=float(
                        np.mean([r["metrics"][mode]["grip_mae"] for r in rows])
                    ),
                )
            )
        result["validation"][mode] = {
            "by_parent": parents,
            "parent_mean": {
                k: float(np.mean([p[k] for p in parents]))
                for k in parents[0]
                if k not in ("seed", "windows", "excluded_partial_windows", "moving")
            },
        }
    for mode in ["flux", "state", "hold", "teacher", "classical"]:
        result["physics"][mode] = {}
        for split, seeds in [("seen", TRAIN), ("validation", VALID)]:
            part = [e for e in episodes if e["variant"] == mode and e["seed"] in seeds]
            if len(part) != len(seeds):
                raise ValueError("Incomplete physical panel")
            result["physics"][mode][split] = dict(
                placed=sum(e["success"] for e in part),
                of=len(part),
                mean_score=float(np.mean([e["score"] for e in part])),
                max_contact_lift_mm=[
                    round(1000 * e["max_contact_lift_m"], 2) for e in part
                ],
                stopped=sum(e["stop"] is not None for e in part),
            )
        if mode in ("teacher", "classical", "hold"):
            continue
        for seed in TRAIN + VALID:
            traces = [
                json.loads(
                    gzip.decompress(
                        (path / f"{name}-{seed}" / "trace.json.gz").read_bytes()
                    )
                )
                for name in ["teacher", mode]
            ]
            result["divergence"][f"{mode}-{seed}"] = divergence(*traces)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    a = p.parse_args()
    (a.path / "summary.json").write_text(json.dumps(analyze(a.path), indent=2) + "\n")
