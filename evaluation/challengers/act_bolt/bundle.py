"""Stage an offline, immutable single-task participant from three pinned Git trees."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANEL = json.loads((HERE / "panel.json").read_text())
GEOMETRY = [
    "challenger.py",
    "clipped_tray.py",
    "kinematics.py",
    "parameters.py",
    "registration.py",
    "tray.py",
    "vision.py",
    "fixture/__init__.py",
    "fixture/perception.py",
    "bolt_transport/__init__.py",
    "bolt_transport/controller.py",
    "bolt_transport/pose.py",
]
LEARNER = ["training/__init__.py"] + [
    f"training/act_bolt/{name}.py"
    for name in ("__init__", "model", "participant", "spec")
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def stage(out, checkpoint, learner_rev, wrapper_rev, calibration, expected_sha):
    if sha(checkpoint / "model.safetensors") != expected_sha:
        raise ValueError("Checkpoint differs from the learning owner's selection")
    meta = json.loads((checkpoint / "export.json").read_bytes())
    if (
        meta["model_sha256"] != expected_sha
        or sha(checkpoint / "config.json") != meta["config_sha256"]
    ):
        raise ValueError("Checkpoint digest mismatch")
    learner = git("rev-parse", learner_rev).decode().strip()
    wrapper = git("rev-parse", wrapper_rev).decode().strip()
    members = json.loads(git("show", f"{learner}:training/act_bolt/parents.json"))
    participants = {
        int(p.split(":")[-1]) for family in members.values() for p in family
    }
    if participants & {c["seed"] for c in PANEL["cases"]}:
        raise ValueError("ACT train/validation and evaluation overlap")
    out.mkdir(parents=True, exist_ok=False)
    src, weights = out / "source", out / "weights"
    (weights / "geometry").mkdir(parents=True)
    for rev, names in [
        (PANEL["champion"], GEOMETRY + ["ATTRIBUTION.md"]),
        (learner, LEARNER),
        (wrapper, ["evaluation/challengers/act_bolt/participant.py"]),
    ]:
        for name in names:
            path = src / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(git("show", f"{rev}:{name}"))
    pins = json.loads(
        git("show", "03d8ec5:evaluation/evidence/run88-handoff/hf-pins.json")
    )
    for name in ("config.json", "calibration.npz"):
        if sha(calibration / name) != pins["source_files"][name]:
            raise ValueError("Calibration digest mismatch")
        shutil.copyfile(calibration / name, weights / "geometry" / name)
    for name in ("model.safetensors", "config.json", "export.json"):
        shutil.copyfile(checkpoint / name, weights / name)
    (src / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "contract": "v0",
                "entry_point": "evaluation.challengers.act_bolt.participant:PickupAndTransport",
            }
        )
        + "\n"
    )
    identity = {
        "champion": PANEL["champion"],
        "pack": PANEL["pack"],
        "learner": learner,
        "wrapper": wrapper,
        "train_validation_sha256": hashlib.sha256(
            git("show", f"{learner}:training/act_bolt/parents.json")
        ).hexdigest(),
        "train_validation_counts": {k: len(v) for k, v in members.items()},
        "checkpoint_sha256": expected_sha,
        "files": {
            str(f.relative_to(out)): sha(f)
            for f in sorted(out.rglob("*"))
            if f.is_file()
        },
    }
    (out / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "checkpoint", "calibration"):
        parser.add_argument(key, type=Path)
    for key in ("learner_rev", "wrapper_rev", "expected_sha"):
        parser.add_argument(key)
    stage(**vars(parser.parse_args()))
