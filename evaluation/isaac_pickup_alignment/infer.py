"""Frozen policy inference. Stdin carries public observation packets only."""

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def load_detector(source, weights):
    sys.path.insert(0, str(source.resolve()))
    os.environ["RC_WEIGHTS_DIR"] = str(weights.resolve())
    calibration = hashlib.sha256((weights / "calibration.npz").read_bytes()).hexdigest()
    if (
        calibration
        != "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060"
    ):
        raise ValueError("Unexpected calibration")
    module, cls = json.loads((source / "manifest.json").read_text())[
        "entry_point"
    ].split(":")
    policy_class = getattr(importlib.import_module(module), cls)

    def infer(packet):
        policy = policy_class()
        policy.load()
        response = policy.act(packet)
        combined = getattr(policy, "original", policy)
        executor = combined.baseline.executor.active
        xy = executor.target
        return {
            "target_xy_m": None if xy is None else np.asarray(xy).tolist(),
            "stage": executor.stage,
            "wrist_refined": bool(getattr(executor, "refined", False)),
            "nonzero_arm": any(np.any(row["values"]) for row in response["actions"]),
            "actions_sha256": hashlib.sha256(
                json.dumps(response, sort_keys=True).encode()
            ).hexdigest(),
        }

    return infer


def load_act(source, weights):
    sys.path.insert(0, str(source.resolve()))
    import torch
    from training.act_bolt.model import INPUTS, restore, sample

    if hashlib.sha256((weights / "model.safetensors").read_bytes()).hexdigest() != (
        "520a842a76111cd40dc9ce1745bc9d41564c8865caf3153bcf307ca6ffc16443"
    ):
        raise ValueError("Unexpected ACT export")
    torch.set_num_threads(2)
    model, inputs = restore(weights, "cpu")

    @torch.inference_mode()
    def infer(packet):
        rgb, state = sample(packet)
        batch = inputs.batch(torch.from_numpy(rgb[None]), torch.from_numpy(state[None]))
        action = inputs.predict(model, batch)[0, 0].tolist()
        features = {}
        for key in INPUTS:
            fmap = model.model.backbone(batch[key])["feature_map"]
            features[key.rsplit(".", 1)[-1]] = fmap.flatten().tolist()
        return {
            "first_action": action,
            "spatial_features": features,
            "shape": list(fmap.shape),
        }

    return infer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("detector", "act"))
    p.add_argument("source", type=Path)
    p.add_argument("weights", type=Path)
    args = p.parse_args()
    infer = (load_act if args.mode == "act" else load_detector)(
        args.source, args.weights
    )
    for line in sys.stdin:
        print(json.dumps(infer(json.loads(line)), allow_nan=False), flush=True)
