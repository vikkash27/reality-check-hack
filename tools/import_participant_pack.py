"""Import the exact supplied archive into an ignored local development directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_tree(destination: Path, config: dict) -> None:
    if (destination / "PUBLISHED_FROM").read_text().strip() != config["published_from"]:
        raise ValueError("PUBLISHED_FROM does not match configs/participant_pack.json")
    for name, expected in config["reference_files"].items():
        if sha256(destination / name) != expected:
            raise ValueError(f"Imported reference differs from the recorded pack: {name}")


def archive_members(source: zipfile.ZipFile, archive_root: str):
    """Validate names once for both initial extraction and later integrity checks."""
    seen_files: set[tuple[str, ...]] = set()
    for member in source.infolist():
        relative = PurePosixPath(member.filename)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in member.filename
                or not relative.parts or relative.parts[0] != archive_root
                or stat.S_ISLNK(member.external_attr >> 16)):
            raise ValueError(f"Unsafe or unexpected archive member: {member.filename}")
        parts = relative.parts[1:]
        if not parts:
            continue
        if not member.is_dir():
            if parts in seen_files:
                raise ValueError(f"Duplicate archive file: {member.filename}")
            seen_files.add(parts)
        yield member, parts


def verify_original_files(destination: Path, archive: Path, config: dict) -> None:
    """Detect edited simulator code/assets; allow new venv/cache files beside them."""
    with zipfile.ZipFile(archive) as source:
        for member, parts in archive_members(source, config["archive_root"]):
            target = destination.joinpath(*parts)
            if any(destination.joinpath(*parts[:index]).is_symlink() for index in range(1, len(parts) + 1)):
                raise ValueError(f"Imported source became a symlink: {'/'.join(parts)}")
            if member.is_dir():
                continue
            expected = hashlib.sha256()
            with source.open(member) as incoming:
                for block in iter(lambda: incoming.read(1024 * 1024), b""):
                    expected.update(block)
            if not target.is_file() or sha256(target) != expected.hexdigest():
                raise ValueError(f"Imported source differs from the archive: {'/'.join(parts)}. "
                                 "Preserve your modified copy separately before reimporting.")


def import_pack(archive: Path, root: Path = ROOT) -> Path:
    config = json.loads((root / "configs/participant_pack.json").read_text())
    if sha256(archive) != config["archive_sha256"]:
        raise ValueError("Archive SHA256 differs from the supplied participant pack. Review the new "
                         "pack and update configs/participant_pack.json deliberately; nothing was imported.")
    destination = root / config["import_destination"]
    if destination.is_symlink():
        raise ValueError(f"Import destination is a symlink: {destination}")
    if destination.exists():
        marker = destination / ".team-import.json"
        if not marker.is_file() or json.loads(marker.read_text()).get("archive_sha256") != config["archive_sha256"]:
            raise ValueError(f"{destination} already exists and is not this verified import. "
                             "Move it aside before importing; it will not be overwritten.")
        verify_tree(destination, config)
        verify_original_files(destination, archive, config)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pack-import-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "pack"
        staging.mkdir()
        with zipfile.ZipFile(archive) as source:
            for member, parts in archive_members(source, config["archive_root"]):
                target = staging.joinpath(*parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(member) as incoming, target.open("wb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing)
                    if member.external_attr >> 16 & 0o111:
                        target.chmod(0o755)
        verify_tree(staging, config)
        (staging / ".team-import.json").write_text(json.dumps({
            "archive_sha256": config["archive_sha256"],
            "published_from": config["published_from"],
        }, indent=2) + "\n")
        os.replace(staging, destination)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    try:
        destination = import_pack(args.archive.expanduser().resolve())
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Import failed: {exc}\n")
    print(f"Verified participant pack: {destination}")
    print("Development assets stay local; they are not part of the submitted code repository.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
