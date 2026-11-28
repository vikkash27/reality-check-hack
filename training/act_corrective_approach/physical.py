"""Run the pinned physical evaluator on the predeclared fresh resets."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def panel():
    return {
        "task": "bolt_to_tray",
        "dx_m": 0.0,
        "cases": [
            {
                "seed": 98171000 + 2 * i,
                "room": ("office", "workshop", "industrial_bay", "real_cell")[i % 4],
                "split": "control" if i < 2 else "eval",
            }
            for i in range(10)
        ],
    }


def trial(args):
    case, arm, output = args
    from evaluation.challengers.act_bolt import run

    from data_pipeline.public_curriculum import collect

    run.boot = lambda: (collect, *collect.runtime())
    run.trial((case, "champion" if arm == "geometric" else "act", output / arm))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("geometric", "original", "corrected", "control"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    registered = json.loads(
        (
            Path(os.environ["CORRECTION_SOURCE"])
            / "evaluation/challengers/act_bolt/panel.json"
        ).read_bytes()
    )
    if registered != panel():
        raise ValueError("Panel differs from protocol")
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(trial, [(case, a.arm, a.output) for case in registered["cases"]]))
