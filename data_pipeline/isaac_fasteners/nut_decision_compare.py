"""Compare pinned public policies on the same mixed-nut training resets as the teacher."""

import argparse
import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2

from data_pipeline.isaac_fasteners.evaluate import CALIBRATION_DIGEST, FROZEN
from data_pipeline.isaac_fasteners.nut_decision import read, task
from data_pipeline.nut_teacher.common import PACK, SIZES, dump, sha
from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import episode
from evaluation.challengers.nut_pose_scale.bench import Instrument, digest


def score(case, *, root, arm, source, weights):
    os.environ.update(RC_WEIGHTS_DIR=str(weights.resolve()), RC_SAFETY_STOP="enforce")
    cv2.setNumThreads(1)
    eng = engine.load()
    if engine.provenance(eng)["bundle_published_from"] != PACK:
        raise ValueError("Wrong native pack")
    sys.path.insert(0, str(source.resolve()))
    module, name = read(source / "manifest.json")["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), name)
    rows = []
    for size in SIZES:
        target = "m" + str(size)
        env = eng.TabletopEnv(task(case, size))
        try:
            meter = Instrument(env)
            env.step = meter.step
            policy = constructor()
            policy.load()
            row = episode(eng, env, policy, case["room"], case["seed"], "anonymous")
            teacher = read(
                root / "episodes" / str(case["seed"]) / str(size) / "episode.json"
            )
            if row["initial_state"] != teacher["initial"]["physics"]:
                raise ValueError("Policy/teacher reset mismatch")
            rows.append(
                {
                    "seed": case["seed"],
                    "size": size,
                    "geometry": case.get("m24_asset", "nut_m24"),
                    "score": row["score"],
                    "success": row["success"],
                    "stop": env.protective_stop,
                    "instruction": row["instruction"],
                    "reset": row["initial_state"],
                    "images": row["initial_images"],
                    "applied_sha256": row["applied_sha256"],
                    "reason": row["reason"],
                    "selected": row["selected"],
                    "steps": row["steps"],
                    "bilateral_samples": meter.pinch_steps[target],
                    "max_bilateral_lift_mm": meter.lift_mm.get(target, 0.0),
                    "clamps": dict(meter.clamps),
                    "decoys_clear": env.last_eval.decoys_clear,
                    "hold": env.hold,
                    "released": env.last_eval.goals[0].released,
                }
            )
            print(arm, case["seed"], size, row["success"], row["score"], flush=True)
        finally:
            env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("releases", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.root / "release_comparison.json"
    if out.exists():
        raise FileExistsError(out)
    weights = args.releases / "weights"
    if digest(weights) != CALIBRATION_DIGEST:
        raise ValueError("Calibration changed")
    arms = {}
    for arm, (rev, expected) in FROZEN.items():
        source = args.releases / "releases" / arm
        if digest(source) != expected:
            raise ValueError("Policy source changed")
        job = partial(score, root=args.root, arm=arm, source=source, weights=weights)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [
                r
                for batch in pool.map(job, read(args.root / "panel.json")["cases"])
                for r in batch
            ]
        arms[arm] = {"revision": rev, "tree_sha256": expected, "rows": rows}
    for a, b in zip(arms["baseline"]["rows"], arms["candidate"]["rows"], strict=True):
        if any(
            a[k] != b[k] for k in ("seed", "size", "reset", "images", "instruction")
        ):
            raise ValueError("Unpaired policy comparison")
    dump(
        out,
        {
            "split": "train",
            "panel_sha256": sha(args.root / "panel.json"),
            "calibration_digest": CALIBRATION_DIGEST,
            "pack": PACK,
            "arms": arms,
        },
    )


if __name__ == "__main__":
    main()
