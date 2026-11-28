"""Run the pinned pack's unchanged official self-test on the staged source and weights."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from .bundle import PANEL, sha


def check(bundle, pack, python, log):
    if (pack / "PUBLISHED_FROM").read_text().strip() != PANEL["pack"]:
        raise ValueError("Wrong organiser pack")
    receipt = json.loads((bundle / "identity.json").read_bytes())
    for name, expected in receipt["files"].items():
        if sha(bundle / name) != expected:
            raise ValueError(f"Staged artifact changed: {name}")
    starter = pack / "starter"
    with tempfile.TemporaryDirectory() as temp:
        src = Path(temp) / "source"
        shutil.copytree(bundle / "source", src)
        for name in ("scripts", "examples"):
            shutil.copytree(starter / name, src / name)
        environment = dict(
            os.environ,
            RC_SDK_DIR=str(starter / "rc_sdk"),
            HF_HUB_OFFLINE="1",
            OMP_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join([str(src), str(starter / "rc_sdk")]),
        )
        with log.open("x") as stream:
            subprocess.run(
                [
                    str(python),
                    "scripts/selftest.py",
                    "--weights",
                    str((bundle / "weights").resolve()),
                ],
                cwd=src,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
    if log.read_text().splitlines()[-1].strip() != "ALL PASS":
        raise ValueError(f"Snapshot selftest incomplete; see {log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("bundle", "pack", "python", "log"):
        parser.add_argument(name, type=Path)
    check(**vars(parser.parse_args()))
