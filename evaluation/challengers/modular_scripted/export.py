"""Compose the frozen submitted policy with this lane's participant-only changes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

BASELINE = "c11228afb56e525935cc41873a57bb8172a947c1"
ROOT = Path(__file__).resolve().parents[3]
PARTICIPANT_FILES = (
    "__init__.py",
    "policy.py",
    "safety.py",
    "reacquire.py",
    "perception.py",
    "servo.py",
)


def export(output, *, repo=ROOT):
    output = Path(output).resolve()
    receipt = output.with_name(output.name + ".manifest.json")
    if output.exists() or receipt.exists():
        raise FileExistsError(output)
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", BASELINE])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "participant"
        stage.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(stage, filter="data")
        package = stage / "modular_scripted"
        package.mkdir()
        for name in PARTICIPANT_FILES:
            shutil.copyfile(Path(__file__).with_name(name), package / name)
        (stage / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "contract": "v0",
                    "entry_point": "modular_scripted.policy:ModularScriptedPolicy",
                }
            )
            + "\n"
        )
        hashes = {
            p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        record = {
            "baseline_revision": BASELINE,
            "challenger_revision": subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip(),
            "participant_sha256": hashes,
            "observation_only": True,
            "weights": "Requires original pinned calibration under /weights; learned perception separately versioned when available",
        }
        stage.rename(output)
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = export(a.output)
    print(
        json.dumps(
            {"output": str(a.output), "files": len(result["participant_sha256"])}
        )
    )


if __name__ == "__main__":
    main()
