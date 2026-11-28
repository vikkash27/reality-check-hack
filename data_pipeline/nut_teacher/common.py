"""Pinned dependencies, immutable training panel, and JSON I/O."""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

TEACHER = "70884103f7517f3aaa7dffef7d4887ca408d4c04"
BACKBONE = "5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed"
BASE = "a2b12e530369e4442b2c26fcf40a2df0ca040dd2"
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
SEEDS = range(11860200, 11860224)
SIZES = (24, 36)
ROLES = ("wrist", "left", "right")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def external(root, name):
    rel = f"training/nut_perception/{name}.py"
    path = root / rel
    pinned = subprocess.check_output(["git", "show", f"{TEACHER}:{rel}"], cwd=REPO)
    if path.read_bytes() != pinned:
        raise ValueError(f"Teacher mismatch in {rel}")
    spec = importlib.util.spec_from_file_location("dex11_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_participant(root):
    entries = subprocess.check_output(
        ["git", "ls-tree", "-r", BACKBONE], cwd=REPO, text=True
    )
    expected = {}
    for line in entries.splitlines():
        info, name = line.split("\t", 1)
        if name.endswith(".py"):
            expected[name] = info.split()[-1]
    actual = {}
    for path in root.rglob("*.py"):
        data = path.read_bytes()
        actual[str(path.relative_to(root))] = hashlib.sha1(
            f"blob {len(data)}\0".encode() + data
        ).hexdigest()
    if actual != expected:
        raise ValueError("Participant code differs from pinned tree")
