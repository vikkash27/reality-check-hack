"""Replay released development and public controls in a fresh process for each arm."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import cv2
from rc_engine.tasks.tabletop import TabletopEnv

from identity import tree
from panel import environment
from worker import HERE, simulate


def controls(arm, source):
    freeze = json.loads((HERE / "freeze.json").read_text())
    assert tree(source) == freeze["arms"][arm]
    assert tree(os.environ["RC_WEIGHTS_DIR"]) == freeze["weights"]
    assert (Path(os.environ["RC_ENGINE_DIR"]).parent / "PUBLISHED_FROM").read_text().strip() == freeze["pack"]
    assert os.environ["RC_SAFETY_STOP"] == "enforce"
    sys.path.insert(0, str(source))
    module, cls = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), cls)
    cv2.setNumThreads(1)

    def trial(env, room_index, seed):
        try:
            policy = constructor()
            policy.load()
            return simulate(env, policy, room_index, seed)
        finally:
            env.close()

    public = [dict(task=task, **trial(TabletopEnv(task), room_index, seed))
              for task, room_index, seed in (("bolt_to_tray", 0, 918164), ("bolt_and_nut_to_fixture", 1, 918166))]
    development = [trial(environment(layout, variant), 1, 918161)
                   for layout, variant in ((0, 0), (0, 1), (2, 1))]
    return dict(public=public, development=development)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=["champion", "challenger"])
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        json.dump(controls(args.arm, args.source.resolve()), f, indent=2)
        f.write("\n")
