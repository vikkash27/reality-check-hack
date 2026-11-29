"""Exercise the offline SDK policy against an actual LeRobot pilot frame."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import time

from PIL import Image
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from rc_sdk.contract import CAMERA_VIEWS, observation_error

from policy.backends.smolvla import SmolVLAEventPolicy


def jpeg_rgb(tensor):
    data = tensor.mul(255).round().to(dtype=torch.uint8).permute(1, 2, 0).numpy()
    with io.BytesIO() as buffer:
        Image.fromarray(data).save(buffer, format="JPEG", quality=95)
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def run(weights, dataset):
    sample = LeRobotDataset(repo_id="local/rc-expert-train", root=dataset)[0]
    state = sample["observation.state"].tolist()
    obs = {
        "schema_version": 3, "episode_id": "g1-offline-smoke", "step": 0, "task_id": "bolt_to_tray",
        "instruction": sample["task"],
        "proprio": {"joint_pos": state[:6], "joint_vel": [0.0] * 6, "gripper": state[6],
                    "ee_pos": [0.5254, -0.0664, 0.3974], "ee_quat": [1.0, 0.0, 0.0, 0.0]},
        "images": {view: jpeg_rgb(sample[f"observation.images.{view}"]) for view in CAMERA_VIEWS},
        "goal": {view: jpeg_rgb(sample[f"observation.images.goal_{view}"]) for view in CAMERA_VIEWS},
    }
    if error := observation_error(obs):
        raise ValueError(error)
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    policy = SmolVLAEventPolicy()
    begin = time.monotonic()
    policy.load()
    loaded = time.monotonic()
    action = policy.act(obs)
    inferred = time.monotonic()
    repeated = policy.act(obs)
    if repeated != action or action["type"] != "action_chunk" or len(action["actions"]) != 16:
        raise ValueError("Offline policy did not produce a repeat-stable 16-row chunk")
    for row in action["actions"]:
        if len(row["values"]) != 6 or any(abs(value) > 0.05 for value in row["values"]) or not 0 <= row["gripper"] <= 1:
            raise ValueError("Offline policy returned an out-of-range event action")
    second = policy.act({**obs, "step": 16})
    if len(second["actions"]) != 16:
        raise ValueError("Offline policy did not replan on the next observation")
    return {
        "mode": "non_promotable_offline_checkpoint_smoke",
        "model_export_sha256": hashlib.sha256((weights / "smolvla_export.json").read_bytes()).hexdigest(),
        "load_seconds": round(loaded - begin, 3),
        "first_act_seconds": round(inferred - loaded, 3),
        "next_act_seconds_includes_memo_check": round(time.monotonic() - inferred, 3),
        "device": policy.backend.device,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "chunk_actions": len(action["actions"]),
        "repeat_identical": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--report", type=Path, help="Write only structured results to this path")
    args = parser.parse_args()
    result = json.dumps(run(args.weights, args.dataset), indent=2) + "\n"
    if args.report:
        staging = args.report.with_name(f".{args.report.name}.tmp")
        staging.write_text(result)
        staging.replace(args.report)
    else:
        print(result, end="")
