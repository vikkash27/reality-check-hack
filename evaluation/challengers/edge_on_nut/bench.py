"""One fresh policy process per arm. All privileged measurements live here."""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import episode, encoded_digest
from evaluation.challengers.nut_pose_scale.bench import Instrument, PUBLIC, digest
from training.nut_perception.scenes import PACK, environment, room

BASE = 98173000
# Paired requests from the previous transfer scene generator, plus untouched stock tasks.
BANKS = {
    "diagnose": [(BASE+i, size) for i in range(8) for size in (24, 36, "stock")],
    "fresh": [(BASE+i, size) for i in range(40, 56) for size in (24, 36)]
             + [(BASE+i, "stock") for i in range(56, 64)],
}


def measure(eng, constructor, seed, size):
    target = "nut" if size == "stock" else f"m{size}"
    env = engine.task_env(eng, PUBLIC) if size == "stock" else environment(eng, seed, size)
    try:
        assert env.enforce_safety_stop
        actor = constructor()
        actor.load()
        act = actor.act
        meter = Instrument(env)
        env.step = meter.step
        trace = []
        reset = {}
        def record(packet):
            pos, rot = env.part_pose(target)
            physical = dict(xyz_mm=(pos*1000).round(2).tolist(), axis_z=round(abs(float(rot[2, 2])), 3),
                            measured_gripper=round(packet["proprio"]["gripper"], 4))
            if packet["step"] == 0:
                reset.update({k: encoded_digest(packet[k]) for k in ("images", "goal", "proprio")})
                reset["axis_z"] = physical["axis_z"]
            response = act(packet)
            stage = actor.diagnostics()["stage"]
            if not trace or trace[-1]["stage"] != stage:
                trace.append(dict(step=packet["step"], stage=stage, **physical))
            return response
        actor.act = record
        row = episode(eng, env, actor, room(seed), seed, "anonymous")
        row.update(size=size, reset=reset, trace=trace, bilateral_steps=dict(meter.pinch_steps),
                   bilateral_lift_mm=meter.lift_mm, clamps=dict(meter.clamps),
                   joint_max=meter.joint_max, grip_range=[meter.grip_min, meter.grip_max],
                   stop=env.protective_stop, safety_peaks=env.safety_peaks,
                   decoys_clear=env.last_eval.decoys_clear, hold_steps=env.hold)
        return row
    finally:
        env.close()


def run(source, arm, bank, shard, shards):
    import sys
    sys.path.insert(0, str(source.resolve()))
    import importlib
    entry = json.loads((source / "manifest.json").read_text())["entry_point"]
    module, name = entry.split(":")
    constructor = getattr(importlib.import_module(module), name)
    import kit_choice
    assert Path(kit_choice.__file__).parent.resolve() == source.resolve()
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    eng = engine.load()
    runtime = engine.provenance(eng)
    assert runtime["bundle_published_from"] == PACK
    meta = dict(runtime=runtime, arm=arm, bank=bank, source=digest(source),
                weights=digest(Path(os.environ["RC_WEIGHTS_DIR"])), opencv=cv2.__version__)
    print("META " + json.dumps(meta), flush=True)
    for seed, size in BANKS[bank][shard::shards]:
        row = measure(eng, constructor, seed, size)
        print("ROW " + json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("arm", choices=("shipping", "rgb", "candidate"))
    p.add_argument("bank", choices=BANKS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    run(**vars(a))
