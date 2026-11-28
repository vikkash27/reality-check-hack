"""Replay proxy increments open-loop through the organiser's public simulator.

Reads labels.npz and episode_manifest.json from build_real_labels and drives the matched public task
(`bolt_to_tray`, or `bolt_and_nut_to_fixture` for both fixture sub-skills) with each episode's unmodified
label rows. The engine applies its own boundary; nothing is clipped here. Part poses come from the sim seed,
not the real scene, so contact and task success are not expected to match the recording.

  python -m data_pipeline.sim_replay --labels DIR --engine-root reality-check-practice/engine [--episodes 0 3]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from data_pipeline import command_labels as cl

SIM_TASK = {"bolt_to_tray": "bolt_to_tray", "bolt_to_fixture": "bolt_and_nut_to_fixture",
            "nut_to_fixture": "bolt_and_nut_to_fixture"}
MAX_LAG = 8
BLOCKED_RAD = 0.1


def replay_episode(env, rows: np.ndarray, seed: int) -> dict:
    from rc_engine.schema import JointDelta  # noqa: PLC0415

    obs = env.reset(seed)
    home_obs = np.asarray(obs.joint_pos, dtype=float)
    scaler = env._speed  # noqa: SLF001

    def scale(start, dq):
        return scaler.scale_step(np.asarray(start, dtype=float), np.asarray(dq, dtype=float))[0]

    predicted, _ = cl.replay_from_home(rows.tolist(), scale)
    sim_q, sim_grip, targets, counts = [], [], [], {"joint_clamp": 0, "tcp_speed": 0, "elbow_speed": 0}
    success_step = None
    for t, row in enumerate(rows):
        result = env.step(JointDelta(values=tuple(float(v) for v in row[:6]), gripper=float(row[6])))
        for k in counts:
            counts[k] += int(result.limits["speed_scaled"][k])
        targets.append(np.array(env.target, dtype=float))
        sim_q.append(np.asarray(result.obs.joint_pos, dtype=float))
        sim_grip.append(float(result.obs.gripper))
        if result.success and success_step is None:
            success_step = t + 1
    return {"home_obs": home_obs, "predicted": np.asarray(predicted), "targets": np.asarray(targets),
            "sim_q": np.asarray(sim_q), "sim_grip": np.asarray(sim_grip), "counts": counts,
            "success_step": success_step}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", type=Path, required=True, help="build_real_labels output directory")
    ap.add_argument("--engine-root", type=Path, required=True)
    ap.add_argument("--episodes", type=int, nargs="*", help="default: every home-start, non-excluded episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="default: <labels>/sim_replay.json")
    args = ap.parse_args()
    sys.path.insert(0, str(args.engine_root.resolve()))
    from rc_engine.tasks.tabletop import TabletopEnv  # noqa: PLC0415

    z = np.load(args.labels / "labels.npz")
    manifest = {m["episode_index"]: m for m in json.loads((args.labels / "episode_manifest.json").read_text())}
    chosen = args.episodes if args.episodes else [e for e, m in manifest.items()
                                                  if m["starts_at_home"] and not m["excluded_episode_reasons"]]
    envs: dict[str, TabletopEnv] = {}
    per_episode, started = [], time.monotonic()
    lag_errors_all = np.zeros(MAX_LAG + 1)
    lag_rows = 0
    for e in chosen:
        meta = manifest[e]
        task = SIM_TASK[meta["task_id"]]
        if task not in envs:
            envs[task] = TabletopEnv(task)
            envs[task].render = False
        m = z["episode_index"] == e
        rows, action, state = z["label"][m].astype(float), z["action_abs"][m].astype(float), z["state"][m].astype(float)
        r = replay_episode(envs[task], rows, args.seed)
        n = len(rows)
        # Lag k: sim measured q after step t+k against the real arm's measured q at t+1 (= action[t]).
        lag_err = np.array([np.abs(r["sim_q"][k:] - action[:n - k, :6]).mean() for k in range(MAX_LAG + 1)])
        best = int(np.argmin(lag_err))
        lag_errors_all += lag_err * (n - np.arange(MAX_LAG + 1)).clip(min=0)
        lag_rows += n
        track = np.abs(r["sim_q"][best:] - r["targets"][:n - best]).max(axis=1)
        command = rows[:, 6]
        open_steady = (command >= 0.79) & (np.r_[np.zeros(10), command[:-10]] >= 0.79)
        per_episode.append({
            "episode_index": e, "task_id": meta["task_id"], "sim_task": task, "actor": meta["actor"],
            "steps": n, "usable_rows": meta["usable_rows"],
            "engine_limit_steps": r["counts"],
            "label_flags": {k: v for k, v in meta["flag_counts"].items() if v},
            "boundary_impl_vs_engine_max_abs_rad": float(np.abs(r["predicted"] - r["targets"]).max()),
            "engine_target_vs_dataset_action_max_abs_rad": float(np.abs(r["targets"] - action[:, :6]).max()),
            "engine_final_target_vs_dataset_final_rad": float(np.abs(r["targets"][-1] - action[-1, :6]).max()),
            "sim_home_obs_vs_dataset_state0_max_abs_rad": float(np.abs(r["home_obs"] - state[0, :6]).max()),
            "sim_vs_real_measured_mean_abs_rad_by_lag": [round(float(v), 5) for v in lag_err],
            "best_lag_steps": best,
            "steps_sim_q_off_target_gt_0_1rad": int((track > BLOCKED_RAD).sum()),
            "sim_gripper_when_command_open_0_8": (round(float(r["sim_grip"][open_steady].mean()), 4)
                                                  if open_steady.any() else None),
            "sim_success_step": r["success_step"],
        })
        print(f"ep {e:2d} {task:24s} n={n:3d} engine_vs_impl={per_episode[-1]['boundary_impl_vs_engine_max_abs_rad']:.2e} "
              f"target_vs_action={per_episode[-1]['engine_target_vs_dataset_action_max_abs_rad']:.4f} "
              f"lag={best} err@lag={lag_err[best]:.4f} clamps={r['counts']['joint_clamp']} "
              f"speed={r['counts']['tcp_speed'] + r['counts']['elbow_speed']} off>{BLOCKED_RAD}={per_episode[-1]['steps_sim_q_off_target_gt_0_1rad']}",
              flush=True)
    clean = [p for p in per_episode if not p["label_flags"]]
    summary = {
        "contract": cl.CONTRACT_ID, "engine_root": str(args.engine_root.resolve()), "seed": args.seed,
        "episodes": len(per_episode), "episodes_without_flagged_rows": len(clean),
        "wall_s": round(time.monotonic() - started, 1),
        "boundary_impl_vs_engine_max_abs_rad": max(p["boundary_impl_vs_engine_max_abs_rad"] for p in per_episode),
        "engine_limit_steps": {k: sum(p["engine_limit_steps"][k] for p in per_episode) for k in ("joint_clamp", "tcp_speed", "elbow_speed")},
        "clean_episodes_target_equals_dataset_action_max_abs_rad": (max(p["engine_target_vs_dataset_action_max_abs_rad"] for p in clean)
                                                                    if clean else None),
        "flagged_episodes_final_target_drift_max_rad": max((p["engine_final_target_vs_dataset_final_rad"] for p in per_episode
                                                            if p["label_flags"]), default=None),
        "sim_vs_real_measured_mean_abs_rad_by_lag": [round(float(v), 5) for v in lag_errors_all / max(lag_rows, 1)],
        "best_lag_histogram": {str(k): sum(1 for p in per_episode if p["best_lag_steps"] == k) for k in range(MAX_LAG + 1)},
        "episodes_with_sim_q_off_target_gt_0_1rad": [p["episode_index"] for p in per_episode if p["steps_sim_q_off_target_gt_0_1rad"]],
        "sim_successes": [p["episode_index"] for p in per_episode if p["sim_success_step"]],
        "verification_scope": {
            "source": "label rows are derived from the recorded absolute rows (exact by construction)",
            "simulation": "engine boundary equivalence, target accumulation, clamp/speed counts and kinematic tracking "
                          "in the public sim with sim-seeded parts; not real-cell contact, not task success",
        },
        "per_episode": per_episode,
    }
    out = args.out or args.labels / "sim_replay.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
