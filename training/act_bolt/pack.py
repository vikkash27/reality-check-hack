"""Produce an offline participant source pack for the pinned organiser runtime."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from .spec import IMAGE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = (
    "training/act_bolt/__init__.py",
    "training/act_bolt/model.py",
    "training/act_bolt/participant.py",
    "training/act_bolt/spec.py",
)


def pack(path, code):
    def at_commit(name):
        return subprocess.check_output(["git", "show", f"{code}:{name}"], cwd=ROOT)

    files = {name: at_commit(name) for name in FILES}
    files["training/__init__.py"] = b""
    files["manifest.json"] = (
        json.dumps(
            {
                "schema_version": 3,
                "contract": "v0",
                "entry_point": "training.act_bolt.participant:Participant",
            }
        )
        + "\n"
    ).encode()
    lock_name = "docs/competition/runtime/locks/requirements.amd64.txt"
    info = {
        "image": IMAGE,
        "code": code,
        "runtime_lock": lock_name,
        "runtime_lock_sha256": hashlib.sha256(at_commit(lock_name)).hexdigest(),
        "runtime_supplies": [
            "torch",
            "torchvision",
            "lerobot",
            "safetensors",
            "numpy",
            "pillow",
            "rc_sdk",
        ],
        "required_weight_files": ["config.json", "export.json", "model.safetensors"],
        "sources": {
            name: hashlib.sha256(value).hexdigest() for name, value in files.items()
        },
    }
    with zipfile.ZipFile(path, "x") as zip_file:
        for name, content in sorted(files.items()):
            zip_file.writestr(zipfile.ZipInfo(name), content)
    info["source_pack_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("code")
    pack(**vars(p.parse_args()))
