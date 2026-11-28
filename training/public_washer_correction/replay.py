"""Capture one pre-intervention public request prefix for an actual online GPU HTTP check."""

import argparse
import gzip
import json
from pathlib import Path

from data_pipeline.sim import engine

from .panel import cases


def capture(output, seed):
    from transfer_dispatch.policy import TransferDispatchPolicy

    group, _, room, task = next(c for c in cases() if c[1] == seed)
    if group != "washer_test":
        raise ValueError("use the frozen washer test panel")
    eng = engine.load()
    env = eng.TabletopEnv(task)
    policy = TransferDispatchPolicy()
    policy.load()
    env.configure_episode("three_view", 1200, None)
    env.render = True
    try:
        obs = env.reset(seed, options={"room": room, "profile": "public"})
        with gzip.open(output, "xt") as stream:
            while True:
                packet = dict(
                    eng.schema.encode_obs(env.spec, env.step_count, obs, 90),
                    episode_id=f"physical-{task}-{seed}",
                )
                stage = getattr(policy.original.baseline.executor.washer, "stage", None)
                response = policy.act(packet)
                print(json.dumps(dict(packet=packet, classical=response)), file=stream)
                if stage == "release":
                    return
                actions = eng.schema.parse_action(response)
                for i, row in enumerate(actions):
                    env.render = i + 1 == len(actions)
                    result = env.step(row)
                    if result.done:
                        raise ValueError("release unreachable")
                obs = result.obs
    finally:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("seed", type=int)
    args = cli.parse_args()
    capture(args.output, args.seed)
