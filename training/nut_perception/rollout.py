"""Matched current-pack terminal measurements. Simulator data stay inside the evaluator."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import episode
from .readout import CachedMaps, Head, image_key, install
from .scenes import PACK, SPLITS, SIZES, environment, observation, room
from .score import rows


def run(a):
    import kit_choice
    from transfer_dispatch.policy import TransferDispatchPolicy
    if Path(kit_choice.__file__).read_bytes() != a.source.joinpath("kit_choice.py").read_bytes():
        raise ValueError("PYTHONPATH selected the wrong execution backbone")
    eng = engine.load()
    if engine.provenance(eng)["bundle_published_from"] != PACK:
        raise ValueError("unexpected pack")
    cases = {(r["parent"], r["size"]): r for r in rows(a.dataset, "test")}
    if a.mode not in ("disabled", "shipping"):
        cache = CachedMaps(a.maps) if a.maps else None
        encoder = cache
        if a.swap == "native_goal":
            # Change only the learned visual branch. Classical proposals, pocket
            # confirmation, instruction, scoring and reset all retain the factual goal.
            lookup = {r["goal"]["right"]: observation(a.dataset, cases[seed, 60-size])["goal"]["right"]
                      for (seed, size), r in cases.items()}
            def encoder(jpeg):
                return cache(lookup.get(image_key(jpeg), jpeg))
        head = Head(a.head) if a.head else None
        if a.swap == "native_instruction":
            original_predict = head.predict
            def swapped_predict(key, x):
                size, field = key.split("_")
                return original_predict(f"{60-int(size)}_{field}", x)
            head.predict = swapped_predict
        install(a.mode, head, encoder)
    for seed in SPLITS["test"]:
        for size in SIZES:
            env = environment(eng, seed, size)
            try:
                assert env.enforce_safety_stop
                policy = TransferDispatchPolicy()
                policy.load()
                other = observation(a.dataset, cases[seed, 60-size])
                expected = observation(a.dataset, cases[seed, size])
                act = policy.act
                def dispatch(packet):
                    if packet["step"] == 0:
                        for key in ("images", "goal", "proprio", "instruction"):
                            assert packet[key] == expected[key], key
                    if a.swap in ("goal", "instruction"):
                        packet = dict(packet)
                        packet[a.swap] = other[a.swap]
                    return act(packet)
                policy.act = dispatch
                step = env.step
                clamps = Counter()
                def instrument(action):
                    target = env.target + action.values
                    assert np.isfinite(target).all() and np.isfinite(action.gripper)
                    assert 0 <= action.gripper <= 1
                    clamps["target"] += int(np.any((target < env.ctrl_range[:6, 0]-1e-9)
                                                   | (target > env.ctrl_range[:6, 1]+1e-9)))
                    result = step(action)
                    clamps.update(result.limits["speed_scaled"])
                    return result
                env.step = instrument
                result = episode(eng, env, policy, room(seed), seed, "anonymous")
                assert result["initial_state"] == cases[seed, size]["state"]
                result.update(size=size, mode=a.mode, swap=a.swap, stop=env.protective_stop,
                              decoys_clear=env.last_eval.decoys_clear, clamps=dict(clamps),
                              safety_peaks=env.safety_peaks, hold_steps=env.hold)
                with a.output.open("a") as f:
                    f.write(json.dumps(result, allow_nan=False) + "\n")
                print(seed, size, a.mode, a.swap, result["success"], flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dataset", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("mode", choices=("disabled", "shipping", "rgb", "flux", "zero"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--maps", type=Path)
    cli.add_argument("--head", type=Path)
    cli.add_argument("--swap", default="none", choices=("none", "instruction", "goal", "native_goal", "native_instruction"))
    args = cli.parse_args()
    if args.output.exists():
        cli.error("use a new output")
    os.environ["RC_SAFETY_STOP"] = "enforce"
    cv2.setNumThreads(1)
    run(args)
