"""Isolate posture evidence on paired rendered views while physics is paused."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np

from evaluation.challengers.day2_camera_binding.benchmark import environment, observe, reset
from .panel import bank


def capture(env, target, seed, room):
    from fixture import perception
    from hover import HEIGHT
    from kinematics import HOME, arm, servo
    from look_controller import pose_viewpoints
    from nut_evidence import agree, wrist_evidence

    initial = reset(env, seed, room)
    xyz, rotation = env.part_pose(target)
    # Simulator truth selects the crop only in this static perception probe.
    # Keep every part fixed and move the camera mathematically, with no physics step.
    expected = "lying" if abs(rotation[2, 2]) > .7 else "on_edge"
    heading = np.arctan2(arm(HOME)[1][1, 0], arm(HOME)[1][0, 0])
    proposals = perception.locate_part(initial, "nut", prior=xyz[:2])
    frames = []
    legacy_wrist = None
    for xy, yaw in pose_viewpoints(xyz[:2], heading):
        q = HOME.copy()
        goal = np.r_[xy, HEIGHT]
        for _ in range(150):
            q += .35 * servo(q, goal, yaw)
        if np.linalg.norm(arm(q)[0] - goal) > .004:
            frames.append(None)
            continue
        env.data.qpos[:6] = q
        mujoco.mj_forward(env.model, env.data)
        obs = observe(env, env._obs())
        if not np.array_equal(env.part_pose(target)[0], xyz):
            raise ValueError("The camera-only probe changed the observed object pose")
        if not frames:
            legacy = perception.locate_part(obs, "nut", prior=xyz[:2])
            if legacy and legacy["source"] == "wrist":
                legacy_wrist = legacy["pose"]
        frames.append(wrist_evidence(obs, xyz[:2]))
    result = agree(*frames)
    fields = ("pose", "size", "rim", "error_px", "margin_px")
    return dict(truth=expected, legacy_side=None if proposals is None else proposals["pose"],
                legacy_wrist=legacy_wrist,
                views=[{k: row[k] for k in fields} if row is not None else None for row in frames],
                verified=None if result is None else result["pose"],
                verified_size=None if result is None else result["size"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    cv2.setNumThreads(1)
    rows = []
    for seed, room, case, task, *_ in bank(args.split):
        if case not in ("near", "far"):
            continue
        target = task["goals"][0]["part"]
        part = next(p for p in task["parts"] if p["id"] == target)
        env = environment(task)
        try:
            row = capture(env, target, seed, room)
        finally:
            env.close()
        rows.append(dict(seed=seed, room=room, case=case, target=target,
                         asset=part["part"], **row))
    with args.output.open("x") as file:
        json.dump(rows, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
