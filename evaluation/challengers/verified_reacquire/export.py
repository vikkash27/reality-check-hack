"""Materialize the frozen submission tree plus the two-file recovery overlay."""

import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"


def export(destination):
    destination.mkdir(parents=True, exist_ok=False)
    archive = subprocess.check_output(
        [
            "git",
            "-C",
            str(Path(__file__).resolve().parents[3]),
            "archive",
            "--format=tar",
            BASE,
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as files:
        files.extractall(destination, filter="data")
    shutil.copyfile(
        Path(__file__).with_name("verified_reacquire.py"),
        destination / "verified_reacquire.py",
    )
    manifest = destination / "manifest.json"
    config = json.loads(manifest.read_text())
    config["entry_point"] = "verified_reacquire:VerifiedPolicy"
    manifest.write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    export(cli.parse_args().destination)
