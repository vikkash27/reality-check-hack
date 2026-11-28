"""Compare a frozen fitted projection and its unchanged starting point on live simulation."""
from collections import Counter
from contextlib import ExitStack
import base64
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time

TASK = "bolt_to_tray"
CAMERAS = ("wrist", "left", "right")


def reset_identity(observation):
    fields = {key: observation[key] for key in ("goal", "images", "instruction", "proprio", "task_id", "step")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make_observation(obs):
    from training.playground_fit_data import frame_array
    from PIL import Image
    import torch

    sample = {}
    for cam in CAMERAS:
        with Image.open(io.BytesIO(base64.b64decode(obs["images"][cam], validate=True))) as image:
            if image.format != "JPEG" or image.size != (640, 360):
                raise ValueError(f"Invalid wire JPEG for {cam}")
            pixels = frame_array(image)
        sample["images." + cam] = torch.from_numpy(pixels.copy())[None].contiguous().to("cuda")
    state = [*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"]]
    sample["state"] = torch.tensor([state], dtype=torch.float32, device="cuda")
    sample["task"] = [obs["instruction"]]
    return sample


def rollout(request, predict, reset_policy, seed, max_steps, variant, output):
    from policy.actions import format_actions

    case = {"task_id": TASK, "seed": seed, "options": {"profile": "public"},
            "camera_configuration": "three_view", "max_steps": max_steps}
    payload = request("reset", case)
    before = reset_identity(payload["observation"])
    # Match the cold inference path before measuring each variant and clear episode memory.
    warm_start = time.monotonic()
    predict(payload["observation"])
    warm_seconds = time.monotonic() - warm_start
    reset_policy()
    timings = []
    start_palm = payload["observation"]["proprio"]["ee_pos"]
    max_palm_travel, max_doneness = 0., 0.
    clip_counts, engine_clamps = Counter(), Counter()
    journal = output / (variant + ".jsonl")
    with journal.open("x") as stream:
        while not payload["done"]:
            t = payload["step"]
            started = time.monotonic()
            rows = predict(payload["observation"])
            clips = []
            action = format_actions(rows, max_actions=16, on_clip=lambda i, c, a, b: clips.append((i, c)))
            timings.append(time.monotonic() - started)
            prev_target = payload["simulator_state"]["target"]
            payload = request("step", {"action": action, "step": t, "episode_id": payload["episode_id"]})
            applied = payload["info"]["applied"]
            if not 1 <= applied <= len(rows) or payload["step"] != t + applied:
                raise ValueError("Wrong simulator action alignment")
            clip_counts.update(c for i, c in clips if i < applied)
            target = payload["simulator_state"]["target"]
            engine_clamps.update(payload["info"]["speed_scaled"])
            entry = {"step": t, "raw_predictions": rows, "command": action, "applied_steps": applied,
                     "net_target_change_rad": [b - a for a, b in zip(prev_target, target, strict=True)],
                     "substep_hashes": payload["info"]["substep_hashes"], "score": payload["score"],
                     "doneness": payload["doneness"], "prediction_s": timings[-1]}
            palm = payload["observation"]["proprio"]["ee_pos"]
            max_palm_travel = max(max_palm_travel, math.dist(palm, start_palm))
            max_doneness = max(max_doneness, payload["doneness"])
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
            if payload["step"] % 256 == 0:
                print(f"{variant}: {payload['step']} steps, score {payload['score']:.3f}", flush=True)
    ordered = sorted(timings)
    return {"variant": variant, "task": TASK, "seed": seed, "step_cap": max_steps, "success": payload["success"],
            "score": payload["score"], "doneness": payload["doneness"], "quality": payload["quality"],
            "end_reason": "success" if payload["success"] else "step_limit",
            "max_chunk_end_palm_displacement_m": max_palm_travel, "max_chunk_end_doneness": max_doneness,
            "steps": payload["step"], "initial_observation_sha256": before, "state_hash": payload["info"]["state_hash"],
            "prediction_calls": len(timings), "prediction_seconds_total": sum(timings),
            "prediction_seconds_p50": ordered[(len(ordered) - 1) // 2],
            "prediction_seconds_p95": ordered[int((len(ordered) - 1) * .95)], "warm_inference_seconds": warm_seconds,
            "command_wrapper_clips_by_channel": clip_counts, "engine_limits": engine_clamps,
            "journal_sha256": hashlib.sha256(journal.read_bytes()).hexdigest()}


def main(fit_run, seed, steps, name):
    import torch
    from worker import ENGINE_PATH, SCRATCH, request as engine_request, service, wait_ready
    from training.playground_fit import load_policy

    base = Path("/flux/models/d540a6a8034004c43eb81758d2ca6ab645882126")
    fit_dir = Path("/flux/runs") / fit_run
    fit_report = (fit_dir / "report.json").read_bytes()
    fit_report_sha = hashlib.sha256(fit_report).hexdigest()
    overlay_sha = json.loads(fit_report)["projection_sha256"]
    output = Path("/flux/runs") / name
    output.mkdir(exist_ok=False)
    report = {"fit_run": fit_run, "trials": [], "journal_volume_directory": str(output),
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "fit_report_sha256": fit_report_sha,
              "fitted_projection_sha256": overlay_sha}
    SCRATCH.mkdir(exist_ok=True)
    (SCRATCH / "nvidia-egl.json").write_text(json.dumps(
        {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}))
    def request(path, body):
        return engine_request(8090, path, body)
    with ExitStack() as stack:
        process = service(stack, "paired_engine", [sys.executable, "-m", "rc_engine", "--tasks", TASK],
                          {**os.environ, "PYTHONPATH": ENGINE_PATH})
        wait_ready(8090, process)
        for variant in ("initial", "fitted"):
            start = time.monotonic()
            policy = load_policy(base, fit_dir, device="cuda", trained=(variant == "fitted"))
            policy.eval()
            policy.reset()
            def predict(obs):
                with torch.inference_mode():
                    prediction = policy.predict_action_chunk(make_observation(obs))
                if tuple(prediction.shape) != (1, 16, 7):
                    raise ValueError(f"Expected the fitted (1,16,7) action chunk, got {tuple(prediction.shape)}")
                return prediction.detach().float().cpu().tolist()[0]
            load_s = time.monotonic() - start
            trial = rollout(request, predict, policy.reset, seed, steps, variant, output)
            trial["load_s"] = load_s
            report["trials"].append(trial)
            print("TRIAL " + json.dumps(trial), flush=True)
            del policy
            gc.collect()
            torch.cuda.empty_cache()
    if report["trials"][0]["initial_observation_sha256"] != report["trials"][1]["initial_observation_sha256"]:
        raise ValueError("Initial states/images differ between variants")
    report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["paired_score_delta"] = report["trials"][1]["score"] - report["trials"][0]["score"]
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("RESULT " + json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
