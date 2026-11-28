"""Score native validation rollouts and compare frozen step-zero visual grounding."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import episode
from evaluation.challengers.nut_pose_scale.bench import Instrument, digest
from training.nut_perception import scenes

FROZEN = {
    "baseline": ("7dc723c6ce81fac35d72a179f6be42bc5663d0c3",
                 "89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6"),
    "candidate": ("c11228afb56e525935cc41873a57bb8172a947c1",
                  "0105e898a977efa38b553a51329f9764b6dd77d143bb0742b4754ed30a74850e"),
}
CALIBRATION_DIGEST = "85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77"


def native_scores(eng, constructor, pack):
    manifest = json.loads((pack / "manifest.json").read_text())
    for case in manifest["cases"]:
        if case["split"] != "val":
            continue
        seed, size = case["parent"], case["size"]
        env = scenes.environment(eng, seed, size)
        try:
            meter = Instrument(env)
            env.step = meter.step
            policy = constructor()
            policy.load()
            row = episode(eng, env, policy, case["room"], seed, "anonymous")
            if row["initial_state"] != case["state"]:
                raise ValueError(f"Reset mismatch for {seed}")
            result = dict(size=size, stop=env.protective_stop, decoys_clear=env.last_eval.decoys_clear,
                          clamps=dict(meter.clamps), pinch_steps=dict(meter.pinch_steps), **row)
            print(seed, size, row["success"], row["score"], env.protective_stop, flush=True)
            yield result
        finally:
            env.close()


def grounding(constructor, data):
    for label in ("native", "val"):
        for row in json.loads((data / f"{label}.json").read_text())["rows"]:
            if row["split"] != "val":
                continue
            policy = constructor()
            policy.load()
            packet = scenes.observation(data, row)
            policy.act(packet)
            diag = policy.diagnostics()
            target = "m" + str(row["size"])
            placement = (diag.get("placements") or [None])[0]
            source_error = None
            if placement:
                xy = row["parts"][target]["xy"]
                source_error = float(1000 * np.linalg.norm(np.asarray(placement["source_xy"]) - xy))
            inventory = [item for item in diag.get("inventory", []) if item["kind"] == "nut"]
            yield dict(parent=row["parent"], renderer=row["renderer"], appearance=row.get("appearance"),
                       source_error_mm=source_error, placement=placement,
                       reason=diag.get("grounding_reason") or diag.get("reason"), stage=diag.get("stage"),
                       true_flat=row["parts"][target]["flat"], nut_proposals=inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=FROZEN, required=True)
    for name in ("source", "weights", "engine", "pack", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verified", type=Path, help="Also measure step-zero proposals across renderers")
    parser.add_argument("--static-only", action="store_true", help="Use the verified images without replaying physics")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output")
    if args.static_only and not args.verified:
        parser.error("--static-only requires --verified")
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    revision, expected_source = FROZEN[args.arm]
    if digest(args.source) != expected_source or digest(args.weights) != CALIBRATION_DIGEST:
        raise ValueError("Frozen policy or calibration has changed")
    eng = engine.load(args.engine)
    runtime = engine.provenance(eng)
    if runtime.pop("bundle_published_from") != scenes.PACK:
        raise ValueError("Unexpected participant pack")
    runtime.pop("engine_dir")
    sys.path.insert(0, str(args.source.resolve()))
    module, cls = json.loads((args.source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), cls)
    report = dict(arm=args.arm, source=revision, calibration_digest=CALIBRATION_DIGEST, runtime=runtime,
                  bundle_published_from=scenes.PACK)
    if not args.static_only:
        report["native"] = list(native_scores(eng, constructor, args.pack))
    if args.verified:
        report["static_grounding"] = list(grounding(constructor, args.verified))
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
