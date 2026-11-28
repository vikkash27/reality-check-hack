"""Diagnose first divergence on the already frozen evaluation panel."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import cv2
from training.nut_perception.scenes import engine, environment, wire
from evaluation.challengers.fastener_goals.benchmark import encoded_digest
from .bench import BANKS


def run(source):
    sys.path.insert(0, str(source.resolve()))
    module, cls = json.loads((source/"manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), cls)
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    eng = engine.load()
    for seed, size in BANKS["fresh"]:
        if size != 24:
            continue
        env = environment(eng, seed, size)
        try:
            obs = dict(wire(eng, env, seed), episode_id="anonymous")
            policy = constructor()
            policy.load()
            response = policy.act(obs)
            print(json.dumps(dict(seed=seed, images=encoded_digest(obs["images"]),
                  reset_response=encoded_digest(response), stage=policy.diagnostics()["stage"],
                  moves=any(any(a["values"]) for a in response["actions"]))), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    run(**vars(p.parse_args()))
