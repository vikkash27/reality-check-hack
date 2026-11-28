"""Offline positive control: feed previously collected public commands until handoff."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["SCALE_ROOT"]).parents[1] / "public-curriculum/stock-v1/episodes"
SEEDS = (7942100, 7942104, 7942106)


def public_cases():
    return [
        {k: meta[k] for k in ("room", "seed")}
        for seed in SEEDS
        for meta in [json.loads((ROOT / f"{seed}-clean/episode.json").read_text())]
    ]


def recorded_control(case):
    from parameters import load_parameters

    from .participant import PickupAndTransport

    if case["seed"] not in SEEDS or case["dx_m"] != 0:
        raise ValueError("Restricted public replay controls")
    folder = ROOT / f"{case['seed']}-clean"
    trajectory = folder / "trajectory.npz"
    meta = json.loads((folder / "episode.json").read_text())
    if (
        case["room"] != meta["room"]
        or hashlib.sha256(trajectory.read_bytes()).hexdigest()
        != meta["trajectory_sha256"]
    ):
        raise ValueError("Replay metadata mismatch")
    with np.load(trajectory, allow_pickle=False) as data:
        recorded = data["action"]

    class Replay:
        def act(self, obs):
            rows = recorded[obs["step"] : obs["step"] + 4]
            if not len(rows):
                rows = [[0.0] * 6 + [1.0]] * 4
            return {
                "type": "action_chunk",
                "actions": [
                    {
                        "type": "joint_delta",
                        "values": list(row[:6]),
                        "gripper": float(row[6]),
                    }
                    for row in rows
                ],
            }

    control = PickupAndTransport()
    control.configure(Replay(), load_parameters().goal_arm_q)
    return control
