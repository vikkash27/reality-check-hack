"""Run a frozen participant source on one shard of the current-pack native public panel."""

import argparse
import base64
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

from data_pipeline.sim import engine
from evaluation.challengers.fixture.benchmark import trial


def run(args):
    import cv2

    cv2.setNumThreads(1)
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    os.environ["RC_SAFETY_STOP"] = "measure"
    sys.path.insert(0, str(args.participant.resolve()))
    module, name = json.loads((args.participant / "manifest.json").read_text())[
        "entry_point"
    ].split(":")
    policy_class = getattr(importlib.import_module(module), name)
    eng = engine.load(args.pack / "engine")
    if (
        args.pack / "PUBLISHED_FROM"
    ).read_text().strip() != "60b22acaa2deda6b93b18d8af04e178f62a7c561":
        raise ValueError("The declared native panel requires the Run 88 event pack")
    env = eng.TabletopEnv(args.task)
    reset = env.reset
    camera_hashes = {}

    def reset_camera_hashes(*pargs, **kwargs):
        obs = reset(*pargs, **kwargs)
        packet = eng.schema.encode_obs(env.spec, 0, obs, 90)
        camera_hashes.clear()
        for group in ("images", "goal"):
            for role in ("wrist", "left", "right"):
                camera_hashes[f"{group}/{role}"] = hashlib.sha256(
                    base64.b64decode(packet[group][role], validate=True)
                ).hexdigest()
        return obs

    env.reset = reset_camera_hashes
    try:
        with args.output.open("x") as out:
            for seed in range(882140 + args.shard, 882172, args.shards):
                policy = policy_class()
                policy.load()
                row = trial(eng, env, policy, seed, 1200)
                row.update(
                    task=args.task,
                    initial_cameras=camera_hashes,
                    protective_stop=env.protective_stop,
                    safety_peaks=env.safety_peaks,
                )
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "participant", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--task", choices=("bolt_to_tray", "bolt_and_nut_to_fixture"), required=True
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    run(parser.parse_args())
