"""Evaluate learned policies on matched, held-out team transfer scenes using native MuJoCo."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

import numpy as np

# Fixed before fitting. These are validation scenes from two withheld family/object pairs.
CASES = ("sphere_capture-60812", "sphere_capture-60813", "peg_socket-60912")


def world_worker(case_id, exchange):
    from data_pipeline.transfer_world import TransferWorld, cases

    case = next(
        c
        for c in cases()
        if c.case_id == case_id and c.split == "validation" and c.feasible
    )
    with closing(
        TransferWorld(case, engine_dir="/pilot/engine", width=192, height=108)
    ) as world:
        world.reset()
        while not world.score()["done"]:
            obs = world.observe()
            data = {}
            for group, prefix in (("images", "images."), ("goal", "images.goal_")):
                for role in ("wrist", "left", "right"):
                    data[prefix + role] = obs[group][role].transpose(2, 0, 1)[None]
            data["state"] = np.asarray(
                [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]],
                dtype=np.float32,
            )
            np.savez(exchange, **data)
            print(
                json.dumps({"instruction": obs["instruction"], "score": world.score()}),
                flush=True,
            )
            commands = json.loads(input())
            for row in commands:
                if world.step(row)["done"]:
                    break
        print(json.dumps({"score": world.score()}), flush=True)


def paired(model, output, initial, final, mode):
    from policy.actions import format_actions
    from training.transfer_fit import copy_parameters, observation, restore

    if mode != "transfer":
        raise ValueError("Only the team transfer suite is supported")
    egl = Path("/scratch/nvidia-egl.json")
    egl.write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": "libEGL_nvidia.so.0"},
            }
        )
    )
    env = {
        **os.environ,
        "PYTHONPATH": "/team:/pilot/engine:/opt/engine-deps",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "__EGL_VENDOR_LIBRARY_FILENAMES": str(egl),
    }
    records, resets = [], {}
    variants = ["legacy", final] if final != "legacy" else ["prefit", final]
    with tempfile.TemporaryDirectory() as tmp:
        exchange = Path(tmp) / "observation.npz"
        for variant in variants:
            if variant == "prefit":
                copy_parameters(model, initial)
            else:
                restore(model, output / variant)
            for case in CASES:
                model.reset()
                trial = {
                    "case": case,
                    "variant": variant,
                    "calls": 0,
                    "max_progress": 0.0,
                    "inference_seconds": 0.0,
                    "clipped_values": 0,
                }
                with subprocess.Popen(
                    [sys.executable, "-u", __file__, case, str(exchange)],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        for line in proc.stdout:
                            row = json.loads(line)
                            score = row["score"]
                            trial["max_progress"] = max(
                                trial["max_progress"], score["progress"]
                            )
                            if score["done"]:
                                trial["outcome"] = score
                                break
                            with np.load(exchange) as z:
                                ar = {k: z[k] for k in z.files}
                            if not trial["calls"]:
                                h = hashlib.sha256(row["instruction"].encode())
                                for k in sorted(ar):
                                    h.update(ar[k].tobytes())
                                digest = h.hexdigest()
                                if resets.setdefault(case, digest) != digest:
                                    raise ValueError("Mismatched paired reset")
                                trial["initial_observation_sha256"] = digest
                            start = time.monotonic()
                            obs = observation(row, ar, model.device)
                            pred = model.predict_action_chunk(obs)[0].cpu().tolist()
                            clips = []
                            wire = format_actions(
                                pred,
                                on_clip=lambda *event, sink=clips: sink.append(event),
                            )
                            commands = [
                                [*a["values"], a["gripper"]] for a in wire["actions"]
                            ]
                            trial["inference_seconds"] += time.monotonic() - start
                            trial["clipped_values"] += len(clips)
                            trial["calls"] += 1
                            proc.stdin.write(json.dumps(commands) + "\n")
                            proc.stdin.flush()
                    finally:
                        if "outcome" not in trial:
                            proc.kill()
                    if proc.wait() or "outcome" not in trial:
                        raise RuntimeError(f"Transfer environment failed: {case}")
                records.append(trial)
                print("TRIAL " + json.dumps(trial), flush=True)
                (output / "rollouts.json").write_text(
                    json.dumps(records, indent=2) + "\n"
                )
    return records


if __name__ == "__main__":
    world_worker(sys.argv[1], Path(sys.argv[2]))
