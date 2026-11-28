"""Repeat the offline update for the M24/M36-to-tray task using the same TRAIN anchors."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from .cases import spec, training


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "previous", type=Path, help="verified v1 run or unpacked immutable export"
    )
    cli.add_argument("--teacher-case", nargs=2, type=int, metavar=("INDEX", "VARIANT"))
    args = cli.parse_args()
    shared = Path(os.environ["DEX12_SHARED"])
    run = Path(os.environ["DEX12_RUN"])
    cases = [dict(c, small_size=24) for c in training(shared)]
    if args.teacher_case:
        from .roll import execute

        i, v = args.teacher_case
        execute(run, "rgb", cases[i], v, run / "train")
        return

    from rc_engine.tasks.tabletop import TableTask
    from .fit import fit

    for i, c in enumerate(cases):
        try:
            TableTask.from_pack(spec(c, 0))
        except ValueError:
            continue
        for v in (0, 1):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    __spec__.name,
                    str(args.previous),
                    "--teacher-case",
                    str(i),
                    str(v),
                ],
                check=True,
            )
    fit(run, shared, args.previous, cases)


if __name__ == "__main__":
    main()
