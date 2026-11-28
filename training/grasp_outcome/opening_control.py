"""Post-hoc terminal replay of the already frozen opening-only classifier."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import cv2

from data_pipeline.sim import engine
from training.playground_fit_data import sha256

from .common import HERE, PROTOCOL, cases
from .model import NAMES
from .rollout import episode
from .student import build


def masked_opening(model):
    # Exactly embed the one-dimensional logistic function in the unchanged
    # student: all other feature coefficients are zero. Timing includes RGB.
    opening = model["opening_only"]
    extra = len(NAMES) - 1
    return {
        "paired": {
            "mean": opening["mean"] + [0.0] * extra,
            "scale": opening["scale"] + [1.0] * extra,
            "coef": opening["coef"] + [0.0] * extra,
        }
    }


def run(root):
    freeze = json.loads((HERE / "evidence/freeze.json").read_text())
    file = root / "frozen/model.json"
    if sha256(file) != freeze["files"]["frozen/model.json"]:
        raise ValueError("Opening control must use the original train-only fit")
    model = masked_opening(json.loads(file.read_text()))
    os.environ["RC_SAFETY_STOP"] = "measure"
    cv2.setNumThreads(1)
    eng = engine.load()
    folder = root / "test/opening_only"
    folder.mkdir(parents=True, exist_ok=False)
    for seed, room, cond in cases("test"):
        start = perf_counter()
        policy = build(model)
        load_s = perf_counter() - start
        env = eng.TabletopEnv(PROTOCOL["task"])
        try:
            r = episode(
                eng,
                env,
                policy,
                folder,
                "test",
                "opening_only",
                seed,
                room,
                cond,
                load_s,
            )
            print(seed, cond, r["end"], flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
