"""Assemble a self-contained fitted FLUX projection snapshot and its companion source tree."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile

BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
UPSTREAM = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
FIT = "playground-20261128T134511Z-3485b12f"
V1_RECIPE = "b1b3aa4421be4d4491ec9b34f041c62c4fcd7c43ef6c550b27a1a01665af3c7e"
REQUIRED = {"flux-3-action-base.safetensors", "video_vae.safetensors", "text_encoder/config.json",
            "text_encoder/model-00001-of-00002.safetensors", "text_encoder/model-00002-of-00002.safetensors"}
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_file(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or ".." in rel.parts or str(rel) != name:
        raise ValueError(f"Invalid inventory path {name!r}")
    path = root / name
    if path.resolve() != root.resolve() / name or not path.is_file():
        raise ValueError(f"Missing regular snapshot file {name}")
    return path


def blob(path):
    return {"size": path.stat().st_size, "sha256": digest(path)}


def verify_snapshot(root, entries):
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir() or p.is_symlink()}
    if actual != set(entries) | {"snapshot_manifest.json"}:
        raise ValueError("Published snapshot contains missing or unexpected files")
    for name, expected in entries.items():
        if blob(local_file(root, name)) != expected:
            raise ValueError(f"Published snapshot differs: {name}")


def package_weights(base, fit, dest, recipe_sha):
    recipe_file = local_file(fit, "recipe.json")
    if digest(recipe_file) != recipe_sha:
        raise ValueError("Fitted recipe checksum differs")
    recipe = json.loads(recipe_file.read_text())
    if (recipe["base"], recipe["upstream"], recipe["horizon"]) != (BASE, UPSTREAM, 16):
        raise ValueError("Incompatible base, source revision or action horizon")
    index = local_file(base, "inventory.json")
    if digest(index) != recipe["inventory_sha256"]:
        raise ValueError("Base inventory differs from the fitted recipe")
    entries = json.loads(index.read_text())
    if len(entries) != 18 or not REQUIRED <= entries.keys():
        raise ValueError("The 18-object base inventory is incomplete")
    sources = {name: local_file(base, name) for name in entries}
    sources.update({"inventory.json": index, "recipe.json": recipe_file, "projection.safetensors": local_file(fit, "projection.safetensors")})
    entries.update({name: blob(sources[name]) for name in ("inventory.json", "recipe.json", "projection.safetensors")})
    if entries["projection.safetensors"]["sha256"] != recipe["projection_sha256"]:
        raise ValueError("Projection checksum differs from the fitted recipe")
    config = {"config_version": 1, "backend": "flux", "runtime": "ur12e_projection", "chunk_size": 16, "recipe_sha256": recipe_sha}
    encoded = (json.dumps(config, sort_keys=True) + "\n").encode()
    entries["policy_config.json"] = {"size": len(encoded), "sha256": hashlib.sha256(encoded).hexdigest()}
    manifest = {"schema": 1, "base_revision": BASE, "upstream_revision": UPSTREAM, "fit": fit.name, "files": entries}
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError("The immutable output cannot be a symbolic link")
    if dest.exists():
        if json.loads(local_file(dest, "snapshot_manifest.json").read_text()) != manifest:
            raise ValueError("Existing immutable snapshot has a different manifest")
        verify_snapshot(dest, entries)
        return manifest
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".flux-export-") as temporary:
        stage = Path(temporary) / "weights"
        stage.mkdir()
        for name, source in sources.items():
            out = stage / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out)
            if blob(out) != entries[name]:
                raise ValueError(f"Exported bytes differ: {name}")
            print(f"Verified {name} ({entries[name]['size']} bytes)", flush=True)
        (stage / "policy_config.json").write_bytes(encoded)
        (stage / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir() or json.loads(local_file(dest, "snapshot_manifest.json").read_text()) != manifest:
                raise
            verify_snapshot(dest, entries)
    return manifest


def archive(repo, revision, paths, dest):
    raw = subprocess.check_output(["git", "-C", repo, "archive", revision, *paths])
    with tarfile.open(fileobj=io.BytesIO(raw)) as src:
        src.extractall(dest, filter="data")


def package_source(team, revision, upstream, dest):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use a full immutable team commit")
    if dest.exists():
        raise ValueError("Choose a new source export location")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
        work = Path(temporary)
        stage = work / "submission"
        stage.mkdir()
        archive(team, revision, ["manifest.json", "Makefile", "policy", "training/__init__.py", "training/modal_pilot.py", "training/flux_pilot_step.py",
                                 "training/playground_fit.py", "training/playground_fit_data.py", "data_pipeline/__init__.py", "data_pipeline/command_labels.py",
                                 "tools/preflight.py",
                                 "tools/model_check.py", "tools/run_checks.py", "scripts", "docs/competition/runtime/release.json",
                                 "tests/test_policy.py", "tests/test_flux_projection.py"], stage)
        archive(upstream, UPSTREAM, ["LICENSE", "NOTICE", "src/flux_action"], work)
        (work / "src/flux_action").rename(stage / "flux_action")
        for name in ("LICENSE", "NOTICE"):
            (work / name).rename(stage / name)
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    weights = commands.add_parser("weights")
    for name in ("base", "fit", "dest"):
        weights.add_argument(f"--{name}", required=True, type=Path)
    weights.add_argument("--recipe-sha", default=V1_RECIPE)
    source = commands.add_parser("source")
    source.add_argument("--team", type=Path, default=ROOT)
    source.add_argument("--revision", required=True)
    source.add_argument("--upstream", required=True, type=Path)
    source.add_argument("--dest", required=True, type=Path)
    args = cli.parse_args()
    if args.command == "weights":
        files = package_weights(args.base, args.fit, args.dest, args.recipe_sha)["files"]
        print(json.dumps({"files": len(files), "bytes": sum(f["size"] for f in files.values()), "dest": str(args.dest)}))
    else:
        print(package_source(args.team, args.revision, args.upstream, args.dest))
