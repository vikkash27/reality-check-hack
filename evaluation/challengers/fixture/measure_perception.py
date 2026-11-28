"""Measure policy estimates against held-apart simulator labels at public resets.

Run with the repository root and evaluation/challengers/vision_ik on PYTHONPATH.
The optional wrist probe renders a diagnostic viewpoint over each ground-truth
part. It measures the camera fit after an ideal approach, separately from whether
a controller can reach that viewpoint. No labels are provided to perception.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from kinematics import HOME, TABLE_Z, servo

from data_pipeline.sim import engine
from evaluation.challengers.fixture import perception


def part_errors(env, kind, detection):
    p, rotation = env.part_pose("small_bolt" if kind == "bolt" else "nut")
    if kind == "bolt":
        pose = "leaning" if abs(rotation[2, 0]) > 0.5 else "lying"
        axis, period = -rotation[:, 0], 2 * math.pi
    elif abs(rotation[2, 2]) < 0.5:
        pose, axis, period = "on_edge", rotation[:, 2], math.pi
    else:
        pose, axis, period = "lying", rotation[:, 0], math.pi / 3
    if detection is None:
        return {"actual_pose": pose, "detected_pose": None}
    yaw_error = (
        detection["yaw"] - math.atan2(axis[1], axis[0]) + period / 2
    ) % period - period / 2
    return {
        "actual_pose": pose,
        "detected_pose": detection["pose"],
        "source": detection["source"],
        "xy_mm": float(1000 * np.linalg.norm(detection["xy"] - p[:2])),
        "yaw_deg": math.degrees(abs(yaw_error)),
    }


def probe_wrist(eng, env, kind, prior):
    pos, _ = env.part_pose("small_bolt" if kind == "bolt" else "nut")
    q = HOME.copy()
    for _ in range(100):
        update = servo(q, np.r_[pos[:2], TABLE_Z + 0.235], 0.0)
        q += update / max(1.0, np.linalg.norm(update) / 0.15)
    env.data.qpos[:6] = q
    eng.mujoco.mj_forward(env.model, env.data)
    obs = eng.schema.encode_obs(env.spec, 0, env._obs(), 90)
    return perception.locate_part(obs, kind, prior)


def run(eng, seed_range, wrist):
    env = eng.TabletopEnv("bolt_and_nut_to_fixture")
    rows = []
    try:
        for seed in seed_range:
            env.configure_episode("three_view", 1200, None)
            env.render = True
            obs = eng.schema.encode_obs(
                env.spec, 0, env.reset(seed, options={"profile": "public"}), 90
            )
            start = time.perf_counter()
            seats = perception.fixture_targets(obs)
            initial = {k: perception.locate_part(obs, k) for k in ("bolt", "nut")}
            row = {
                "seed": seed,
                "room": env.episode.room,
                "reset_perception_ms": (time.perf_counter() - start) * 1000,
            }
            if seats is not None:
                for k, seat in [("hole", "bore_m16"), ("pocket", "hex_m30")]:
                    row[k + "_mm"] = float(
                        1000 * np.linalg.norm(seats[k + "_xy"] - env.seats[seat].xy)
                    )
                row["fixture_yaw_error_deg"] = math.degrees(
                    abs(seats["fixture_yaw"] - env.seats["hex_m30"].yaw)
                )
            for k, d in initial.items():
                row[k] = part_errors(env, k, d)
            if wrist:
                for k, d in initial.items():
                    if d is not None:
                        row["wrist_" + k] = part_errors(
                            env, k, probe_wrist(eng, env, k, d["xy"])
                        )
            rows.append(row)
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument(
        "--engine-dir", type=Path, default=Path(".local/contestant-pack/engine")
    )
    parser.add_argument("--wrist", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    eng = engine.load(args.engine_dir)
    result = {
        "engine": engine.provenance(eng),
        "perception_sha256": hashlib.sha256(
            Path(perception.__file__).read_bytes()
        ).hexdigest(),
        "public_task": "bolt_and_nut_to_fixture",
        "profile": "public",
        "jpeg_quality": 90,
        "rows": run(eng, range(args.start, args.start + args.count), args.wrist),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
