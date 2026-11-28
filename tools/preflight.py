"""Cheap repository checks; the organiser's practice tool remains authoritative."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
IGNORE_PARTS = {".git", ".local", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules"}
BINARY_SUFFIXES = {".so", ".pyd", ".dylib", ".dll", ".exe", ".o", ".a", ".whl", ".ptx", ".cubin", ".fatbin", ".pyc"}
ARCHIVE_SUFFIXES = {".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar"}
WEIGHT_SUFFIXES = {".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".gguf"}


def source_files(root: Path) -> tuple[list[Path], str]:
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                             text=True, capture_output=True)
        if top.returncode == 0 and Path(top.stdout.strip()).resolve() == root.resolve():
            visible = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                                     capture_output=True, check=True)
            names = sorted({os.fsdecode(name) for name in visible.stdout.split(b"\0") if name})
            return [root / name for name in names], "working source (tracked + untracked, respecting Git ignores)"
    except (OSError, subprocess.SubprocessError):
        pass
    return [p for p in root.rglob("*") if (p.is_file() or p.is_symlink())
            and not any(part in IGNORE_PARTS for part in p.relative_to(root).parts)], "working source tree (no populated Git index)"


def inspect(root: Path) -> tuple[list[str], int, int, str]:
    errors: list[str] = []
    files, scope = source_files(root)
    try:
        manifest = json.loads((root / "manifest.json").read_text())
        if not isinstance(manifest, dict):
            raise ValueError("manifest.json must contain a JSON object")
        if manifest.get("contract") != "v0" or manifest.get("schema_version") != 3:
            errors.append('manifest.json requires contract "v0" and schema_version 3')
        entry = manifest.get("entry_point", "")
        if not isinstance(entry, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", entry):
            errors.append("This scaffold expects a class entry point package.module:Class")
        else:
            top = entry.split(":")[0].split(".")[0]
            release = json.loads((root / "docs/competition/runtime/release.json").read_text())
            reserved = set(release.get("reserved_modules", [])) | {"rc_sdk", "rc_runtime", "torch", "lerobot"}
            if top in reserved or top in getattr(sys, "stdlib_module_names", set()):
                errors.append(f"Entry package {top!r} collides with the runtime")
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f"Cannot validate manifest/runtime inventory: {exc}")
    count = total = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            errors.append(f"Symlinks are rejected: {relative}")
            continue
        if not path.is_file():
            errors.append(f"Tracked path is missing: {relative}")
            continue
        if relative.startswith("rc_sdk/"):
            continue  # The image replaces this official development copy.
        size = path.stat().st_size
        count += 1
        total += size
        if size > 20 * 1024 * 1024:
            errors.append(f"File exceeds 20 MiB: {relative}")
        suffix = path.suffix.lower()
        if suffix in BINARY_SUFFIXES | ARCHIVE_SUFFIXES:
            errors.append(f"Rejected compiled/archive file: {relative}")
        if suffix in WEIGHT_SUFFIXES:
            errors.append(f"Put model weights in Hugging Face, not Git: {relative}")
        if (path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example")
                or path.name in {"id_rsa", "id_ed25519", "credentials.json"} or suffix in {".key", ".pem"}):
            errors.append(f"Local credential file must not be tracked: {relative}")
        if relative in {"sitecustomize.py", "usercustomize.py"}:
            errors.append(f"Reserved interpreter startup file: {relative}")
    if count > 2000:
        errors.append(f"Repository exceeds 2000 files: {count}")
    if total > 200 * 1024 * 1024:
        errors.append(f"Repository exceeds 200 MiB: {total} bytes")
    return errors, count, total, scope


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    args = parser.parse_args()
    errors, count, total, scope = inspect(args.repo.resolve())
    print(f"Preflight scope: {scope}; {count} files, {total / 1024 / 1024:.2f} MiB")
    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    if errors:
        return 1
    print("PASS: cheap repository preflight. Run official practice for the full submission checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
