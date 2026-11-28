"""Assemble an isolated scratch snapshot and run the organiser self-test on the hybrid."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def check(weights, log):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pack = root / "candidate"
        pack.mkdir()
        snapshot = root / "weights"
        shutil.copytree(os.environ["RC_WEIGHTS_DIR"], snapshot)
        shutil.copy2(weights / "flux.npz", snapshot / "flux.npz")
        shutil.copytree(ROOT / "scripts", pack / "scripts")
        for folder in ("examples", "rc_sdk"):
            (pack / folder).symlink_to(ROOT / folder, target_is_directory=True)
        (pack / "manifest.json").write_text(
            json.dumps(
                dict(
                    schema_version=3,
                    contract="v0",
                    entry_point="training.scale_public_fit.participant:ScalePolicy",
                )
            )
        )
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                [
                    str(ROOT),
                    os.environ["PC_TEACHER"],
                    str(ROOT / "rc_sdk"),
                    os.environ.get("PYTHONPATH", ""),
                ]
            ),
        )
        with log.open("w") as out:
            subprocess.run(
                [sys.executable, "scripts/selftest.py", "--weights", str(snapshot)],
                cwd=pack,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
            )
    if not log.read_text().rstrip().endswith("ALL PASS"):
        raise ValueError("actual-model self-test did not pass")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("log", type=Path)
    a = p.parse_args()
    check(a.weights, a.log)
