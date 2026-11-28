"""Run the predeclared train or frozen development panel with fresh processes."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .cases import development, spec, training


def jobs(split):
    from rc_engine.tasks.tabletop import TableTask

    if split == "train":
        cases = training(Path(os.environ["DEX12_SHARED"]))
        arms = ["rgb"]
    else:
        cases = development()
        arms = ["prior", "old", "updated", "rgb"]
    for i, case in enumerate(cases):
        if "xy" in case:
            try:
                TableTask.from_pack(spec(case, 0))
            except ValueError:
                if split != "train":
                    raise
                continue
        for arm in arms:
            for variant in range(2 if "xy" in case else 1):
                yield [
                    sys.executable,
                    "-m",
                    "training.incremental_goals.roll",
                    split,
                    arm,
                    str(i),
                    str(variant),
                ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["train", "development"])
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(subprocess.check_call, jobs(args.split)))
