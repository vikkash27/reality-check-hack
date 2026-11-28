"""Check the actual guarded participant in an isolated submission-shaped directory."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GEOMETRY = (
    "challenger.py",
    "kinematics.py",
    "clipped_tray.py",
    "registration.py",
    "parameters.py",
    "tray.py",
    "vision.py",
    "fixture/__init__.py",
    "fixture/perception.py",
    "bolt_transport/__init__.py",
    "bolt_transport/pose.py",
    "bolt_transport/controller.py",
)


def check_guard(dest):
    root = Path("/team")
    geometry = dest / "geometry"
    geometry.mkdir()
    for name in ("calibration.npz", "config.json"):
        shutil.copyfile(Path("/calibration") / name, geometry / name)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "submission"
        for name in GEOMETRY:
            (src / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / "teacher" / name, src / name)
        for name in (
            "training/__init__.py",
            "evaluation/challengers/act_bolt/participant.py",
            *[
                "training/act_bolt/" + f + ".py"
                for f in ("__init__", "spec", "participant", "model")
            ],
        ):
            (src / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, src / name)
        shutil.copytree(root / "scripts", src / "scripts")
        (src / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "contract": "v0",
                    "entry_point": "evaluation.challengers.act_bolt.participant:PickupAndTransport",
                }
            )
        )
        from os import environ

        test = subprocess.run(
            [
                sys.executable,
                "-I",
                str(src / "scripts/selftest.py"),
                "--weights",
                str(dest),
            ],
            cwd=src,
            env={k: v for k, v in environ.items() if k != "PYTHONPATH"},
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        (dest / "guard-selftest.txt").write_text(test.stdout + test.stderr)
        if test.returncode or not test.stdout.strip().endswith("ALL PASS"):
            raise RuntimeError(
                "Guard self-test: " + test.stdout[-1000:] + test.stderr[-1000:]
            )
    files = {
        str(f.relative_to(dest)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(dest.rglob("*"))
        if f.is_file()
    }
    (dest / "identity.json").write_text(json.dumps(files, indent=2) + "\n")
