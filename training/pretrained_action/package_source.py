"""Materialise the direct-action participant code and a root manifest from frozen Git objects."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

FIT = "300317b66cfc06d9f79434788e24d1e0e44342f4"
LOADER = "a6fa5770744e81403d53b853cc8891fa4a980f01"
MODEL_FILES = (
    "__init__.py",
    "model.py",
    "smol/__init__.py",
    "smol/model.py",
    "smol/participant.py",
    "spatial/__init__.py",
    "spatial/model.py",
    "spatial/participant.py",
)


def build(destination, repo, fit=FIT):
    manifest = {
        "contract": "v0",
        "schema_version": 3,
        "entry_point": "training.pure_vla.smol.participant:SmolParticipant",
    }
    refs = {f"training/pure_vla/{name}": fit for name in MODEL_FILES}
    refs["training/pretrained_action/smol_base.py"] = LOADER
    refs["training/__init__.py"] = fit
    files = {
        name: subprocess.check_output(
            ["git", "-C", str(repo), "show", f"{commit}:{name}"]
        )
        for name, commit in refs.items()
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    destination.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, data in files.items():
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return {"fit_source": fit, "loader_source": LOADER, "files": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--fit-revision", default=FIT)
    args = parser.parse_args()
    print(json.dumps(build(args.destination, args.repo, args.fit_revision), indent=2))
