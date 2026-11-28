"""Exercise the phase-qualified entry with the frozen model and organiser checks."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ENTRY = "training.scale_public_fit.phase_participant:PhaseLockedPolicy"


def check(weights, log):
    with tempfile.TemporaryDirectory(prefix="rc-phase-selftest-") as temporary:
        root = Path(temporary)
        source, snapshot = root / "source", root / "weights"
        source.mkdir()
        shutil.copytree(os.environ["RC_WEIGHTS_DIR"], snapshot)
        shutil.copy2(weights / "flux.npz", snapshot / "flux.npz")
        shutil.copytree(ROOT / "scripts", source / "scripts")
        for folder in ("examples", "rc_sdk"):
            (source / folder).symlink_to(ROOT / folder, target_is_directory=True)
        (source / "manifest.json").write_text(json.dumps(dict(
            schema_version=3, contract="v0", entry_point=ENTRY)))
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join([
            str(ROOT), os.environ["PC_TEACHER"], str(ROOT / "rc_sdk"),
            os.environ.get("PYTHONPATH", "")])
        with log.open("w") as output:
            subprocess.run([sys.executable, "scripts/selftest.py", "--weights", str(snapshot)],
                           cwd=source, env=environment, stdout=output,
                           stderr=subprocess.STDOUT, check=True)
    if not log.read_text().rstrip().endswith("ALL PASS"):
        raise ValueError("phase-qualified actual-model self-test failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    check(args.weights, args.log)
