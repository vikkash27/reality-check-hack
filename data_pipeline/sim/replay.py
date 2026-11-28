"""Replay a recorded demonstration's wire actions on a fresh engine and check it reproduces.

Fast path (default): the env without rendering; compares the engine's per-step state hash and the
success predicate. `--render`: through the engine's EpisodeManager with rendering on, also comparing
every policy-camera JPEG with the recorded files.

    <engine venv python> -m data_pipeline.sim.replay .local/sim_demos/<run_id> [--render]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import engine as engine_mod

CAMERAS = ("wrist", "left", "right")


def wire_action(row: np.ndarray) -> dict:
    return {"type": "joint_delta", "values": [float(v) for v in row[:6]], "gripper": float(row[6])}


def replay_fast(eng, task_id: str, seed: int, profile: str, max_steps: int, actions: np.ndarray,
                expected_hashes: list[str] | None = None) -> dict:
    env = engine_mod.task_env(eng, task_id)
    env.render = False
    env.configure_episode("three_view", max_steps, None)
    started = time.perf_counter()
    env.reset(seed, options={"profile": profile})
    mismatch, result, hashes = None, None, []
    for t, row in enumerate(actions):
        (action,) = eng.schema.parse_action(wire_action(row))
        result = env.step(action)
        hashes.append(env.state_hash())
        if expected_hashes is not None and mismatch is None and hashes[-1] != expected_hashes[t]:
            mismatch = t + 1
        if result.done:
            break
    elapsed = time.perf_counter() - started
    return {
        "mode": "fast", "steps": env.step_count, "success": bool(result and result.success),
        "done": bool(result and result.done), "score": float(result.score) if result else 0.0,
        "first_hash_mismatch_step": mismatch,
        "hashes_match": expected_hashes is not None and mismatch is None and len(hashes) == len(expected_hashes),
        "steps_per_second": env.step_count / elapsed if elapsed > 0 else None,
    }


def replay_rendered(eng, episode_dir: Path, meta: dict, actions: np.ndarray, expected_hashes: list[str]) -> dict:
    task_id = meta["task_id"]
    env = engine_mod.task_env(eng, task_id)
    manager = eng.EpisodeManager({task_id: env}, meta["jpeg_quality"])
    reset = manager.reset(meta["reset_request"])
    image_mismatch = _image_mismatches(episode_dir, 0, reset["observation"]["images"])
    goal_mismatch = [cam for cam in CAMERAS if _sha(base64.b64decode(reset["observation"]["goal"][cam]))
                     != _sha((episode_dir / "goal" / f"{cam}.jpg").read_bytes())]
    hash_mismatch, payload = None, reset
    for t, row in enumerate(actions):
        payload = manager.step({"episode_id": reset["episode_id"], "step": t, "action": wire_action(row)})
        if hash_mismatch is None and payload["info"]["state_hash"] != expected_hashes[t]:
            hash_mismatch = t + 1
        image_mismatch += _image_mismatches(episode_dir, t + 1, payload["observation"]["images"])
        if payload["done"]:
            break
    return {"mode": "rendered", "steps": payload["step"], "success": bool(payload.get("success")),
            "first_hash_mismatch_step": hash_mismatch, "hashes_match": hash_mismatch is None,
            "goal_view_mismatches": goal_mismatch, "image_mismatches": len(image_mismatch),
            "first_image_mismatch": image_mismatch[0] if image_mismatch else None}


def _image_mismatches(episode_dir: Path, step: int, images: dict) -> list[str]:
    out = []
    for cam in CAMERAS:
        path = episode_dir / "images" / cam / f"{step:04d}.jpg"
        if not path.is_file() or _sha(path.read_bytes()) != _sha(base64.b64decode(images[cam])):
            out.append(f"{cam}/{step:04d}")
    return out


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_episode(episode_dir: Path) -> tuple[dict, np.ndarray, list[str]]:
    meta = json.loads((episode_dir / "episode.json").read_text())
    arrays = np.load(episode_dir / "arrays.npz")
    hashes = [json.loads(line)["state_hash"] for line in (episode_dir / "steps.jsonl").read_text().splitlines()]
    return meta, arrays["action"], hashes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--engine-dir", default=None)
    parser.add_argument("--render", action="store_true", help="replay with rendering and compare every JPEG")
    args = parser.parse_args(argv)
    eng = engine_mod.load(args.engine_dir)
    meta, actions, hashes = load_episode(args.episode_dir)
    if args.render:
        report = replay_rendered(eng, args.episode_dir, meta, actions, hashes)
    else:
        report = replay_fast(eng, meta["task_id"], meta["seed"], meta["profile"], meta["max_steps"], actions, hashes)
    report["recorded_success"] = meta["outcome"]["success"]
    report["recorded_steps"] = meta["outcome"]["steps"]
    ok = report["hashes_match"] and report["success"] == meta["outcome"]["success"] \
        and report["steps"] == meta["outcome"]["steps"] and not report.get("image_mismatches") \
        and not report.get("goal_view_mismatches")
    report["reproduced"] = bool(ok)
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
