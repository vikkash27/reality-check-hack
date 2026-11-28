"""Capture paired, scored VisionIK trials in a private, in-process public practice engine.

Use the practice engine's Python with OpenCV installed. From the team checkout:
  python -m data_pipeline.sim.playground --seeds 10002 10004 --out .local/playground/data-v1

A row at step t pairs the exact observed JPEGs images/<role>/<t:04d>.jpg and
pre-action proprio with one applied command. The gripper channel is absolute.
The policy is called at its native chunk cadence. Gripper interventions leave controller state untouched. The explicitly
assisted missed_grasp_retry variant also requests the release controller's existing retry stage when its empty gripper is about to transfer. A new run refuses to overwrite an existing episode directory.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from evaluation.kazy_release import CODE, MODEL, verify
from . import engine
from .seeds import REPO, check_seed

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
TASK = "bolt_to_tray"
VARIANTS = ("clean", "delayed_close", "missed_grasp", "blocked_grasp", "missed_grasp_retry")


def parent(seed):
    group = f"{TASK}:{seed}"
    bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5
    return group, "validation" if bucket == 0 else "train"


def load_policy(release):
    verify(release)
    source = release / "code"
    # The published SHA alone doesn't detect edits to a local checkout.
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--", ".", ":(exclude)__pycache__"]):
        raise ValueError("VisionIK source checkout has local changes")
    sys.path[:0] = [str(source), str(REPO / "rc_sdk")]
    os.environ["RC_WEIGHTS_DIR"] = str(release / "weights")
    from challenger import VisionIK
    policy = VisionIK()
    policy.load()
    return policy


def load_local_export(release):
    """Load a frozen, hash-manifested local challenger without claiming a public pin."""
    manifest = json.loads((release / "release.json").read_text())
    if manifest["entry_point"] != "challenger:VisionIK":
        raise ValueError("Local capture currently supports challenger:VisionIK exports")
    for name, checksum in manifest["files_sha256"].items():
        path = (release / name).resolve()
        if not path.is_relative_to(release.resolve()) or not path.is_file():
            raise ValueError(f"Invalid local release path: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Local release file changed: {name}")
    for name in ("code/challenger.py", "code/manifest.json", "weights/config.json", "weights/calibration.npz"):
        if name not in manifest["files_sha256"]:
            raise ValueError(f"Missing local release identity: {name}")
    sys.path[:0] = [str(release / "code"), str(REPO / "rc_sdk")]
    os.environ["RC_WEIGHTS_DIR"] = str(release / "weights")
    from challenger import VisionIK
    policy = VisionIK()
    policy.load()
    return policy


def force_open(variant, stage, offset, has_retried):
    if variant == "blocked_grasp":
        return stage in {"close", "lift"}
    if has_retried:
        return False
    if variant == "delayed_close":
        return stage == "close" and offset < 12
    if variant in {"missed_grasp", "missed_grasp_retry"}:
        return stage == "close" or (stage == "lift" and offset < 12)
    return False


def label(rows, variant, success):
    injected = [r["step"] for r in rows if r["injected"]]
    # A retry begins a new grasp attempt. Exclude every action from any failed earlier attempt.
    retry_starts = [r["step"] for i, r in enumerate(rows) if r["stage"] == "retry"
                    and (i == 0 or rows[i - 1]["stage"] != "retry")]
    last_retry = retry_starts[-1] if retry_starts else 0
    for row in rows:
        if variant == "clean":
            segment = "clean"
        elif row["injected"]:
            segment = "intervention"
        elif injected and row["step"] > injected[-1]:
            segment = "recovery"
        else:
            segment = "prefix"
        row["segment"] = segment
        row["imitation_ok"] = bool(success and row["step"] >= last_retry and segment in {"clean", "recovery"})


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def record(eng, release, seed, variant, out_root, max_steps, *, local_export=False):
    import numpy as np
    from .record import _write_images
    from .replay import CAMERAS, replay_fast
    import cv2
    check_seed(seed)
    policy = load_local_export(release) if local_export else load_policy(release)
    release_manifest = json.loads((release / "release.json").read_text()) if local_export else None
    group, split = parent(seed)
    out = out_root / f"{TASK}_s{seed}_{variant}"
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    for cam in CAMERAS:
        (out / "images" / cam).mkdir(parents=True)
    (out / "goal").mkdir()
    env = eng.TabletopEnv(TASK)
    manager = eng.EpisodeManager({TASK: env}, 90)
    request = {"task_id": TASK, "seed": seed, "camera_configuration": "three_view",
               "max_steps": max_steps, "options": {"profile": "public"}}
    rows = []
    calls = []
    stage_start = {}
    assisted_retry_at = None
    try:
        payload = manager.reset(request)
        instruction = payload["observation"]["instruction"]
        for cam in CAMERAS:
            (out / "goal" / f"{cam}.jpg").write_bytes(base64.b64decode(payload["observation"]["goal"][cam]))
        while not payload["done"]:
            obs = dict(payload["observation"], episode_id=payload["episode_id"])
            # Intervention-aware demonstration teacher. Only this paired variant may
            # request the published retry routine. It uses the observed gripper,
            # retains the camera-derived object prior, and never reads object state.
            if (variant == "missed_grasp_retry" and assisted_retry_at is None
                    and getattr(policy, "stage", None) == "transfer" and any(r["injected"] for r in rows)
                    and obs["proprio"]["gripper"] < 0.10):
                assisted_retry_at = obs["step"]
                policy.stage = "retry"
                policy.stage_step = obs["step"]
            stage = getattr(policy, "stage", "detect")
            has_retried = getattr(policy, "retries", 0) > 0
            call_start = time.monotonic()
            response = policy.act(obs)
            calls.append(time.monotonic() - call_start)
            stage_start.setdefault(stage, payload["step"])
            actions = response.get("actions", [response])
            for proposed in actions:
                t = payload["step"]
                obs = payload["observation"]
                target_before = payload["simulator_state"]["target"]
                _write_images(out, t, obs["images"])
                injected = force_open(variant, stage, t - stage_start[stage], has_retried) and proposed["gripper"] != 1.0
                sent = dict(proposed, gripper=1.0) if injected else proposed
                payload = manager.step({"episode_id": payload["episode_id"], "step": t, "action": sent})
                info = payload["info"]
                if info["applied"] != 1 or payload["step"] != t + 1:
                    raise RuntimeError("engine did not apply exactly one transition")
                actual = np.subtract(payload["simulator_state"]["target"], target_before)
                rows.append({"step": t, "stage": stage, "injected": injected, "proprio": obs["proprio"],
                             "proposed_action": [*proposed["values"], proposed["gripper"]],
                             "sent_action": [*sent["values"], sent["gripper"]], "action": [*actual, sent["gripper"]],
                             "applied": info["applied"], "state_hash": info["state_hash"],
                             "speed_scaled": info["speed_scaled"], "success": payload["success"],
                             "score": payload["score"], "doneness": payload["doneness"]})
                if payload["done"]:
                    break
        _write_images(out, payload["step"], payload["observation"]["images"])
    finally:
        env.close()
    replay = replay_fast(eng, TASK, seed, "public", max_steps,
                         np.array([r["sent_action"] for r in rows]), [r["state_hash"] for r in rows])
    consistent = (replay["hashes_match"] and replay["success"] == payload["success"]
                  and replay["steps"] == payload["step"] and replay["score"] == payload["score"])
    label(rows, variant, consistent and payload["success"])
    (out / "steps.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    result = {"schema_version": 1, "parent_id": group, "split": split, "variant": variant, "seed": seed,
              "task_id": TASK, "instruction": instruction, "reset_request": request,
              "outcome": {k: payload[k] for k in ("success", "step", "score", "quality", "doneness")},
              "final_proprio": payload["observation"]["proprio"], "replay": replay,
              "reproduced": consistent, "segment_counts": dict(Counter(r["segment"] for r in rows)),
              "imitation_rows": sum(r["imitation_ok"] for r in rows), "stage_first_step": stage_start,
              "retries": getattr(policy, "retries", 0), "assisted_retry_at": assisted_retry_at,
              "release_code": ("local-manifest-sha256:" + hashlib.sha256((release / "release.json").read_bytes()).hexdigest()) if local_export else CODE,
              "release_model": release_manifest["files_sha256"]["weights/calibration.npz"] if local_export else MODEL,
              "release_manifest": release_manifest,
              "engine": engine.provenance(eng), "opencv": cv2.__version__,
              "generator_sha256": SOURCE_SHA256,
              "elapsed_seconds": time.monotonic() - started, "policy_s": sum(calls), "policy_calls": len(calls)}
    write_json(out / "episode.partial", result)
    (out / "episode.partial").rename(out / "episode.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--release", type=Path, default=REPO / ".local/releases/kazy" / f"{CODE}-{MODEL}")
    parser.add_argument("--local-export", action="store_true", help="Verify release.json hashes for a frozen local challenger")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine-dir")
    parser.add_argument("--max-steps", type=int, default=420)
    args = parser.parse_args()
    for seed in args.seeds:
        check_seed(seed)
    eng = engine.load(args.engine_dir)
    for seed in args.seeds:
        for variant in args.variants:
            result = record(eng, args.release.resolve(), seed, variant, args.out, args.max_steps,
                            local_export=args.local_export)
            print(json.dumps({k: result[k] for k in ("parent_id", "split", "variant", "outcome", "imitation_rows",
                                                     "reproduced")}), flush=True)


if __name__ == "__main__":
    main()
