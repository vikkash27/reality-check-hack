"""Record one scripted-teacher demonstration on the practice engine, in-process, then replay-check it.

    <engine venv python> -m data_pipeline.sim.record --seed 10002 [--out .local/sim_demos]

Drives the engine's own EpisodeManager (the /reset and /step handlers without HTTP), so the saved
observations are the exact wire payloads a policy receives. Writes, under <out>/<run_id>/:

    episode.json   task, seed, instruction, goal metadata, plan, outcome, phases, timing, provenance
    steps.jsonl    one row per control step: phase, wire action, engine info, outcome fields, proprio
    arrays.npz     action (T,7), measured proprio (T+1,...), commanded target (T+1,6), part pose (T+1,3)
    images/<cam>/<step>.jpg  the policy JPEGs (step 0 is the reset observation)
    goal/<cam>.jpg           the episode's goal views
    snapshot_initial.json    the engine's replay snapshot at reset

A demonstration is accepted only when the engine reports success and the fast replay reproduces every
state hash and the outcome. Seeds in the evaluation banks (configs/evaluation.json) are refused.
"""
from __future__ import annotations

import argparse
import base64
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import engine as engine_mod
from .replay import CAMERAS, replay_fast, wire_action
from .teacher import BoltToTrayTeacher, UnsupportedScene

REPO = Path(__file__).resolve().parents[2]
EVAL_CONFIG = REPO / "configs" / "evaluation.json"
MAX_STEPS = 1200


def check_seed(seed: int, config_path: Path = EVAL_CONFIG) -> None:
    """Refuse evaluation-bank seeds and seeds below the generation start."""
    config = json.loads(config_path.read_text())
    banks = {name: set(v["seeds"]) for name, v in config.items() if isinstance(v, dict) and "seeds" in v}
    hits = sorted(name for name, seeds in banks.items() if seed in seeds)
    if hits:
        raise ValueError(f"seed {seed} is in evaluation bank(s) {hits}")
    start = config.get("generation", {}).get("suggested_seed_start")
    if start is not None and seed < start:
        raise ValueError(f"generation seeds start at {start}; got {seed}")


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def git_revision() -> dict:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_paths": [line[3:] for line in run("git", "status", "--porcelain").splitlines()]}


def proprio_row(proprio: dict) -> dict:
    return {k: proprio[k] for k in ("joint_pos", "joint_vel", "gripper", "ee_pos", "ee_quat")}


def record(eng, task_id: str, seed: int, out_root: Path, *, profile: str = "public", max_steps: int = MAX_STEPS,
           jpeg_quality: int = 90, run_id: str | None = None, argv: list[str] | None = None) -> dict:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = run_id or f"{task_id}_s{seed}_{stamp}"
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    for cam in CAMERAS:
        (out / "images" / cam).mkdir(parents=True)
    (out / "goal").mkdir()

    t_start = time.perf_counter()
    env = eng.TabletopEnv(task_id)
    manager = eng.EpisodeManager({task_id: env}, jpeg_quality)
    t_built = time.perf_counter()
    reset_request = {"task_id": task_id, "seed": seed, "camera_configuration": "three_view",
                     "max_steps": max_steps, "options": {"profile": profile}}
    reset = manager.reset(reset_request)
    t_reset = time.perf_counter()
    obs = reset["observation"]
    for cam in CAMERAS:
        (out / "goal" / f"{cam}.jpg").write_bytes(base64.b64decode(obs["goal"][cam]))
    (out / "snapshot_initial.json").write_text(json.dumps(reset["simulator_state"]))

    ep = env.episode
    scene = {"variant": env.variant, "room": ep.room, "fixture": {"x": ep.fixture.x, "y": ep.fixture.y,
             "yaw": ep.fixture.yaw}, "clutter": list(env.active_clutter), "part": env.task.parts[0].part.part_id}
    base = {"run_id": run_id, "task_id": task_id, "seed": seed, "profile": profile, "max_steps": max_steps,
            "jpeg_quality": jpeg_quality, "reset_request": reset_request, "instruction": obs["instruction"],
            "goal_metadata": reset["goal_metadata"], "scene": scene,
            "action_convention": "values: six commanded-target increments (rad, engine clamps to 0.05); "
                                 "gripper: absolute opening, 1 open, 0 closed",
            "teacher": {"name": "BoltToTrayTeacher", "module": "data_pipeline.sim.teacher",
                        "privileged_state": True}}
    try:
        teacher = BoltToTrayTeacher(env, eng.mujoco)
    except UnsupportedScene as exc:
        meta = {**base, "outcome": {"success": False, "steps": 0, "failure_phase": "plan", "reason": str(exc)},
                "accepted": False, "provenance": _provenance(eng, argv)}
        (out / "episode.json").write_text(json.dumps(meta, indent=2))
        return meta
    base["teacher"]["plan"] = teacher.plan_info

    rows, actions = [], []
    proprio = [proprio_row(obs["proprio"])]
    targets = [reset["simulator_state"]["target"]]
    parts = [env.part_pose(teacher.part.name)[0].tolist()]
    _write_images(out, 0, obs["images"])
    payload, step, phase = reset, 0, "approach"
    t_loop = time.perf_counter()
    while not payload["done"]:
        delta, gripper, phase = teacher.act(step)
        action = wire_action(np.concatenate([delta, [gripper]]))
        payload = manager.step({"episode_id": reset["episode_id"], "step": step, "action": action})
        step = payload["step"]
        teacher.observe(payload["simulator_state"]["target"])
        obs = payload["observation"]
        _write_images(out, step, obs["images"])
        actions.append([*action["values"], action["gripper"]])
        proprio.append(proprio_row(obs["proprio"]))
        targets.append(payload["simulator_state"]["target"])
        parts.append(env.part_pose(teacher.part.name)[0].tolist())
        info = payload["info"]
        rows.append({"step": step, "phase": phase, "action": action, "state_hash": info["state_hash"],
                     "applied": info["applied"], "speed_scaled": info.get("speed_scaled"),
                     "safety_peaks": info.get("safety_peaks"), "done": payload["done"],
                     "success": payload["success"], "score": payload["score"], "doneness": payload["doneness"],
                     "quality": payload["quality"], "quality_limit": payload["quality_limit"],
                     "proprio": proprio[-1], "commanded_target": targets[-1], "part_pos": parts[-1]})
    t_done = time.perf_counter()

    (out / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    np.savez_compressed(
        out / "arrays.npz", action=np.array(actions, dtype=np.float64),
        joint_pos=np.array([p["joint_pos"] for p in proprio]), joint_vel=np.array([p["joint_vel"] for p in proprio]),
        gripper=np.array([p["gripper"] for p in proprio]), ee_pos=np.array([p["ee_pos"] for p in proprio]),
        ee_quat=np.array([p["ee_quat"] for p in proprio]), commanded_target=np.array(targets),
        part_pos=np.array(parts))

    success = bool(payload["success"])
    ev = env.last_eval
    outcome = {"success": success, "steps": step, "score": payload["score"], "doneness": payload["doneness"],
               "speed": payload["speed"], "quality": payload["quality"], "quality_limit": payload["quality_limit"],
               "violations": list(ev.violations) if ev else [],
               "speed_scaled_total": {k: sum((r["speed_scaled"] or {}).get(k, 0) for r in rows)
                                      for k in ("tcp_speed", "elbow_speed", "joint_clamp")},
               "final_part_pos": parts[-1], "teacher_checks": teacher.state.checks,
               "failure_phase": None if success else teacher.failure_phase(phase)}
    replay = replay_fast(eng, task_id, seed, profile, max_steps, np.array(actions), [r["state_hash"] for r in rows])
    reproduced = replay["hashes_match"] and replay["success"] == success and replay["steps"] == step
    meta = {**base, "outcome": outcome,
            "phases": [{"name": n, "first_step": s} for n, s in teacher.state.phase_starts],
            "replay": {**replay, "reproduced": bool(reproduced)},
            "accepted": bool(success and reproduced),
            "timing": {"build_s": t_built - t_start, "reset_s": t_reset - t_built, "rollout_s": t_done - t_loop,
                       "rollout_steps_per_second": step / (t_done - t_loop) if step else None,
                       "peak_rss_mb": peak_rss_mb()},
            "provenance": _provenance(eng, argv)}
    (out / "episode.json").write_text(json.dumps(meta, indent=2))
    return meta


def _write_images(out: Path, step: int, images: dict) -> None:
    for cam in CAMERAS:
        (out / "images" / cam / f"{step:04d}.jpg").write_bytes(base64.b64decode(images[cam]))


def _provenance(eng, argv: list[str] | None) -> dict:
    return {"engine": engine_mod.provenance(eng), "repo": git_revision(), "host": platform.node(),
            "command": argv, "recorded_at": datetime.now(timezone.utc).isoformat()}


def summary(meta: dict, out_root: Path) -> dict:
    keep = ("run_id", "task_id", "seed", "profile", "instruction", "scene", "outcome", "phases", "replay",
            "accepted", "timing")
    return {**{k: meta[k] for k in keep if k in meta}, "output_dir": str((out_root / meta["run_id"]).resolve()),
            "provenance": {"engine": meta["provenance"]["engine"], "repo": meta["provenance"]["repo"]}}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="bolt_to_tray", choices=["bolt_to_tray"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--profile", default="public", choices=["public"])
    parser.add_argument("--out", type=Path, default=REPO / ".local" / "sim_demos")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--engine-dir", default=None)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--summary", type=Path, default=None, help="also write the compact summary JSON here")
    args = parser.parse_args(argv)
    check_seed(args.seed)
    eng = engine_mod.load(args.engine_dir)
    meta = record(eng, args.task, args.seed, args.out, profile=args.profile, jpeg_quality=args.jpeg_quality,
                  run_id=args.run_id, argv=["-m", "data_pipeline.sim.record", *argv])
    report = summary(meta, args.out)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if meta["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
