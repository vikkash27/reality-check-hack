"""Rebuild the grey-kit participant and verify it against its frozen Git and AMD64 identities."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from evaluation.challengers.kit_grounding.export import export
from evaluation.kazy_release import HASHES

ROOT = Path(__file__).resolve().parents[2]
HANDOFF = "fe715440f211271b6cbacc51aa0d691f778d4bcd"
INCUMBENT = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
RUNTIME = ROOT / "evaluation/evidence/run88-handoff/runtime.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory(root):
    files = {}
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a real directory: {root}")
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unexpected file type: {path}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = digest(path.read_bytes())
    return files


def identity(files):
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def archive(commit):
    return zipfile.ZipFile(io.BytesIO(subprocess.check_output(
        ["git", "archive", "--format=zip", commit], cwd=ROOT)))


def compare(label, actual, expected):
    changed = sorted(k for k in actual.keys() & expected.keys() if actual[k] != expected[k])
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    if missing or extra or changed:
        raise ValueError(f"{label}: missing={missing}, extra={extra}, changed={changed}")


def verify(candidate, weights):
    with archive(INCUMBENT) as source:
        expected = {p.filename: digest(source.read(p)) for p in source.infolist() if not p.is_dir()}
    files = inventory(candidate)
    compare("participant", files, expected)
    snapshot = inventory(weights)
    compare("calibration snapshot", snapshot, HASHES)
    measured = json.loads(RUNTIME.read_text())["kit"]
    if measured["code"] != INCUMBENT:
        raise ValueError("AMD64 reference is a different release")
    result = {"submission": identity(files), "weights": identity(snapshot)}
    compare("AMD64 mounted inventories", result, {key: measured["identity"][key] for key in result})
    return result


def build(destination, weights):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        handoff = Path(tmp) / "handoff"
        with archive(HANDOFF) as upstream:
            upstream.extractall(handoff)
        staged = Path(tmp) / "candidate"
        export(handoff, staged)
        result = verify(staged, weights)
        staged.rename(destination)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("participant", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    operation = build if args.mode == "build" else verify
    print(json.dumps(operation(args.participant, args.weights), indent=2))
