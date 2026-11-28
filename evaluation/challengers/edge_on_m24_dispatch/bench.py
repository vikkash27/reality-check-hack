"""Evaluator-only truth and full post-limit stream digests on unfiltered layouts."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import cv2
from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import encoded_digest, episode
from evaluation.challengers.nut_pose_scale.bench import Instrument, PUBLIC, digest
from training.nut_perception.scenes import PACK, environment, room

from .export import TREES

BANKS = {
    "known": [(98173044, 36), (98173045, 24), (98173044, 24), (98173048, 24)],
    "fresh": [(seed, size) for seed in range(98178000, 98178080) for size in (24, 36)]
             + [(seed, task) for seed in range(98178080, 98178100)
                for task in (PUBLIC, "bolt_to_tray")],
}


def measure(eng, constructor, seed, variant):
    env = (environment(eng, seed, variant) if isinstance(variant, int)
           else engine.task_env(eng, variant))
    try:
        assert env.enforce_safety_stop
        actor = constructor()
        actor.load()
        act = actor.act
        meter = Instrument(env)
        env.step = meter.step
        reset = {}
        def record(packet):
            if packet["step"] == 0:
                reset.update({k: encoded_digest(packet[k]) for k in ("images", "goal", "proprio")})
                reset["pose"] = {k: abs(float(env.part_pose(k)[1][2, 2])) for k in env.part_body}
            return act(packet)
        actor.act = record
        row = episode(eng, env, actor, room(seed), seed, "anonymous")
        goals = {item.goal.part for item in env.last_eval.goals}
        row.update(variant=variant, reset=reset, gate=actor.diagnostics().get("gate"),
                   decoy_contacts=sorted(row["first_contact"].keys() - goals),
                   placed=sorted(g.goal.part for g in env.last_eval.goals if g.met),
                   bilateral_lift_mm=meter.lift_mm, clamps=dict(meter.clamps),
                   stop=env.protective_stop, safety_peaks=env.safety_peaks,
                   decoys_clear=env.last_eval.decoys_clear)
        return row
    finally:
        env.close()


def run(source, arm, bank, shard, shards):
    sys.path.insert(0, str(source.resolve()))
    module, name = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), name)
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    eng = engine.load()
    runtime = engine.provenance(eng)
    assert runtime["bundle_published_from"] == PACK
    assert digest(source) == TREES[arm], f"unexpected {arm} export"
    print("META " + json.dumps(dict(runtime=runtime, arm=arm, bank=bank, source=digest(source),
          weights=digest(Path(os.environ["RC_WEIGHTS_DIR"])), opencv=cv2.__version__)), flush=True)
    for seed, variant in BANKS[bank][shard::shards]:
        print("ROW " + json.dumps(measure(eng, constructor, seed, variant), allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("arm", choices=("shipping", "previous", "candidate"))
    p.add_argument("bank", choices=BANKS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    run(**vars(p.parse_args()))
