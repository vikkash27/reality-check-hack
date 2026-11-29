"""Validate and freeze completed render shards before a training job starts."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile

from data_pipeline.modular_perception.capture import CLASSES, canonical, write_json


def verify_shard(root):
    root = Path(root).resolve()
    raw = (root / "manifest.json").read_bytes()
    expected = (root / "manifest.sha256").read_text().strip()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Manifest checksum mismatch: {root}")
    manifest = json.loads(raw)
    if manifest["schema"] != "modular-perception-v1" or manifest["classes"] != list(CLASSES):
        raise ValueError(f"Incompatible shard: {root}")
    for name, checksum in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Shard checksum mismatch: {path}")
    records = json.loads((root / "records.json").read_text())
    if len(records) != manifest["parents"] or sum(len(r["frames"]) for r in records) != manifest["images"]:
        raise ValueError(f"Manifest count mismatch: {root}")
    for record in records:
        if {(f["role"], f["view"]) for f in record["frames"]} != {
                (r, v) for r in ("current", "goal") for v in ("wrist", "left", "right")}:
            raise ValueError("Missing or duplicate current/goal camera role")
        if any(f["parent_id"] != record["parent_id"] or f["split"] != record["split"] for f in record["frames"]):
            raise ValueError("Frame/parent split mismatch")
        if record["episode"]["room"] in manifest.get("heldout_rooms", []) and record["split"] == "train":
            raise ValueError("Held-out room leaked into training")
        if 900000 <= record["seed"] <= 900199 and record["split"] != "test":
            raise ValueError("Held-out seed leaked")
    return manifest, records


def build_snapshot(shards, output, *, require_validation=True, audited=None, progress=None):
    """Copy verified shards into an immutable fixed dataset; no training sees live appends."""
    # Keep the stable logical mount path in data.yaml across Modal containers.
    output = Path(os.path.abspath(str(output)))
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(str(output) + ".lock")
    lock.mkdir()
    temporary = None
    try:
        if output.exists():
            raise FileExistsError(output)
        temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
        for kind in ("segment", "pose"):
            for folder in ("images", "labels"):
                for split in ("train", "val", "test"):
                    (temporary / kind / folder / split).mkdir(parents=True)
        parents, frames, sources = {}, set(), []
        counts = dict(train=0, val=0, test=0)
        expected_copies = {}
        for shard in sorted(map(lambda p: Path(p).resolve(), shards)):
            if audited is None:
                manifest, records = verify_shard(shard)
            else:
                manifest, records, audit_digest = audited[str(shard)]
                if sha256((shard / "manifest.json").read_bytes()).hexdigest() != audit_digest:
                    raise ValueError("Audited source manifest changed before copy")
            sources.append(dict(path=str(shard), manifest_sha256=sha256((shard / "manifest.json").read_bytes()).hexdigest()))
            for record in records:
                parent, split = record["parent_id"], record["split"]
                if parent in parents and parents[parent] != split:
                    raise ValueError(f"Parent split leakage: {parent}")
                parents[parent] = split
                for frame in record["frames"]:
                    stem = Path(frame["image"]).stem
                    if stem in frames:
                        raise ValueError(f"Duplicate frame: {stem}; don't include overlapping shards")
                    frames.add(stem)
                    counts[split] += 1
                    for kind in ("segment", "pose"):
                        for folder, suffix in (("images", ".png"), ("labels", ".txt")):
                            relative = Path(kind) / folder / split / (stem + suffix)
                            # Copy, rather than link to mutable producers. Snapshot owns its bytes.
                            shutil.copyfile(shard / relative, temporary / relative)
                            expected_copies[str(relative)] = manifest["files"][str(relative)]
            if progress:
                progress(dict(phase="copying", copied_images=sum(counts.values())))
        if not counts["train"] or (require_validation and not counts["val"]):
            raise ValueError(f"Need nonempty train and held validation sets, got {counts}")
        for kind in ("segment", "pose"):
            config = dict(path=str(output / kind), train="images/train", val="images/val", test="images/test",
                          names=list(CLASSES) if kind == "segment" else ["fixture"])
            if kind == "pose":
                config.update(kpt_shape=[14, 3], flip_idx=list(range(14)))
            write_json(temporary / kind / "data.yaml", config)
        inventory = {str(p.relative_to(temporary)): sha256(p.read_bytes()).hexdigest()
                     for p in sorted(temporary.rglob("*")) if p.is_file()}
        for name, expected in expected_copies.items():
            if inventory[name] != expected:
                raise ValueError(f"Copied bytes differ from independently audited source: {name}")
        result = dict(schema="modular-perception-snapshot-v1", sources=sources, counts=counts,
                      parents=parents, files=inventory)
        write_json(temporary / "snapshot.json", result)
        (temporary / "snapshot.sha256").write_text(sha256((temporary / "snapshot.json").read_bytes()).hexdigest() + "\n")
        temporary.rename(output)
        temporary = None
        return result
    finally:
        if temporary is not None:
            shutil.rmtree(temporary)
        lock.rmdir()


def verify_snapshot(root):
    root = Path(root).resolve()
    raw = (root / "snapshot.json").read_bytes()
    if sha256(raw).hexdigest() != (root / "snapshot.sha256").read_text().strip():
        raise ValueError("Snapshot checksum mismatch")
    snapshot = json.loads(raw)
    for name, checksum in snapshot["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Frozen snapshot mutated: {name}")
    return sha256(raw).hexdigest(), snapshot
