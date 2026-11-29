"""Derive bolt-heavy train crops from the certified segmentation source masks."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import ceil, isfinite
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image

from training.modular_perception.image_index import APPROVAL_SHA, choose_parents

from .capture import (
    CAMERAS,
    CLASSES,
    HEIGHT,
    PACK_REVISION,
    WIDTH,
    digest,
    joined_polygon,
    write_json,
)

TARGET = CLASSES.index("bolt_m16x50")
CONFUSERS = {CLASSES.index("bolt_m24x70"), CLASSES.index("bolt_m30x100")}
ROLES = {(role, view) for role in ("current", "goal") for view in CAMERAS}
SCHEMA = "modular-m16-segment-crops-v1"


@dataclass(frozen=True)
class Source:
    root: Path
    hashes: dict[str, str]
    record: dict


def checked_bytes(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Byte digest mismatch: {path}")
    return data


def child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or PurePosixPath(relative).is_absolute():
        raise ValueError(f"Source path escapes its root: {relative}")
    return path


def open_inputs(approval_path, index_path, index_sha):
    approval = json.loads(checked_bytes(approval_path, APPROVAL_SHA))
    index = json.loads(checked_bytes(index_path, index_sha))
    run_id = approval["production_run_id"]
    approved = [
        (source_key(r["path"], run_id), r["manifest_sha256"])
        for r in approval["shards"]
    ]
    indexed = [
        (source_key(r["path"], run_id), r["manifest_sha256"]) for r in index["sources"]
    ]
    if (
        approval["status"] != "APPROVED"
        or approval["participant_revision"] != PACK_REVISION
        or index["schema"] != "modular-certified-image-index-v1"
        or index["approval_sha256"] != APPROVAL_SHA
        or index["fast_training_subset"] is not False
        or indexed != approved
    ):
        raise ValueError(
            "Require the original matched main segmentation source and approval"
        )
    return approval, index


def source_key(approved_path, run_id):
    parts = PurePosixPath(approved_path).parts
    start = parts.index("frames")
    if parts[start + 1] != run_id:
        raise ValueError(
            f"Shard is outside the approved production run: {approved_path}"
        )
    return PurePosixPath(*parts[start:])


def source_records(approval, index, mount, sample_shards, protected_seeds):
    selected = approval["shards"]
    if sample_shards:
        selected = []
        for name in dict.fromkeys(sample_shards):
            matches = [r for r in approval["shards"] if r["path"].endswith("/" + name)]
            if len(matches) != 1:
                raise ValueError(
                    f"Sample shard must select exactly one approved source: {name}"
                )
            selected.extend(matches)
    excluded = set(index["excluded_parent_ids"])
    seen = set()
    for ref in selected:
        root = child(mount, source_key(ref["path"], approval["production_run_id"]))
        manifest = json.loads(
            checked_bytes(root / "manifest.json", ref["manifest_sha256"])
        )
        hashes = manifest["files"]
        records = json.loads(
            checked_bytes(root / "records.json", hashes["records.json"])
        )
        if (
            manifest["schema"] != "modular-perception-v1"
            or manifest["participant_revision"] != PACK_REVISION
            or manifest["label_writer_sha256"] != approval["label_writer_sha256"]
            or tuple(manifest["classes"]) != CLASSES
            or manifest["parents"] != len(records)
        ):
            raise ValueError(
                f"Shard metadata differs from certified production source: {root}"
            )
        for record in records:
            parent, split, seed = (record[k] for k in ("parent_id", "split", "seed"))
            if parent in seen or parent != digest([manifest["task_hash"], seed])[:24]:
                raise ValueError(f"Duplicate or invalid parent identity: {parent}")
            seen.add(parent)
            if split != "train" or parent in excluded:
                continue
            if (
                index["parents"].get(parent) != "train"
                or record["episode"]["room"] in manifest["heldout_rooms"]
                or seed in protected_seeds
                or 900000 <= seed <= 900199
            ):
                raise ValueError(
                    f"Protected source tagged as training: {parent} (seed {seed})"
                )
            frames = record["frames"]
            if (
                len(frames) != len(ROLES)
                or {(f["role"], f["view"]) for f in frames} != ROLES
                or any(
                    f["split"] != "train" or f["parent_id"] != parent for f in frames
                )
            ):
                raise ValueError(f"Invalid six-view source for {parent}")
            yield Source(root, hashes, record)
    if not sample_shards and seen != set(index["parents"]):
        raise ValueError("Approved shard parents differ from the frozen index")


def crop_window(bbox, min_side):
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT):
        raise ValueError(f"Invalid frame bounding box: {bbox}")
    width, height = x1 - x0, y1 - y0
    span = max(width, height)
    if span > HEIGHT or width * height < 16:
        return None
    side = min(HEIGHT, max(min_side, ceil(span / 0.60)))
    left = min(WIDTH - side, max(0, (x0 + x1 - side) // 2))
    top = min(HEIGHT - side, max(0, (y0 + y1 - side) // 2))
    return left, top, left + side, top + side


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def select_crops(sources, positive_limit, negative_ratio, min_side):
    positives, negatives = {}, {}
    for source in sources:
        record = source.record
        parent = record["parent_id"]
        choices = {"m16": [], "hard_negative": []}
        for frame in record["frames"]:
            visible_m16 = [
                obj["bbox_xyxy"]
                for obj in frame["objects"]
                if obj["class_id"] == TARGET and obj.get("bbox_xyxy")
            ]
            for obj in frame["objects"]:
                cls = obj["class_id"]
                if (cls not in CONFUSERS and cls != TARGET) or not obj.get("bbox_xyxy"):
                    continue
                window = crop_window(obj["bbox_xyxy"], min_side)
                if not window:
                    continue
                kind = "m16" if cls == TARGET else "hard_negative"
                if kind == "hard_negative" and any(
                    overlaps(window, target) for target in visible_m16
                ):
                    continue
                priority = digest(
                    [parent, frame["view"], frame["role"], obj["instance_id"]]
                )
                choices[kind].append((priority, frame, obj, window))
        for kind, cohort in (("m16", positives), ("hard_negative", negatives)):
            if choices[kind]:
                cohort[parent] = {
                    "parent_id": parent,
                    "task_id": record["task_id"],
                    "room": record["episode"]["room"],
                    "source": source,
                    "choice": min(choices[kind], key=lambda x: x[0]),
                    "kind": kind,
                }
    if not positives or not negatives or len(positives.keys() | negatives.keys()) < 2:
        raise ValueError("Need disjoint positive and hard-negative training parents")
    negative_only = negatives.keys() - positives.keys()
    positive_count = min(positive_limit, len(positives))
    if not negative_only and positive_count == len(positives):
        positive_count -= 1  # Reserve a separate parent for at least one hard negative.
    negative_count = min(
        ceil(positive_count * negative_ratio),
        len(negatives),
        len(negative_only) + len(positives) - positive_count,
    )
    negative_only_count = min(len(negative_only), negative_count)
    selected_negatives = choose_parents(
        [negatives[p] for p in negative_only], negative_only_count
    )
    mixed_count = negative_count - negative_only_count
    if mixed_count:
        selected_negatives += choose_parents(
            [negatives[p] for p in negatives.keys() & positives.keys()], mixed_count
        )
    used = {r["parent_id"] for r in selected_negatives}
    return (
        choose_parents(
            [r for p, r in positives.items() if p not in used], positive_count
        )
        + selected_negatives
    )


def remap_instances(mask, objects):
    """Keep each visible ID in one YOLO row, even if clipping separates its contour."""
    height, width = mask.shape
    by_id = {obj["instance_id"]: obj["class_id"] for obj in objects}
    if len(by_id) != len(objects):
        raise ValueError("Duplicate instance in annotation roster")
    rows = []
    for instance in map(int, np.unique(mask)):
        if instance == 0:
            continue
        class_id = by_id.get(instance, -1)
        if not 0 <= class_id < len(CLASSES):
            raise ValueError(f"Unknown instance/class in source mask: {instance}")
        ys, xs = np.where(mask == instance)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        binary = (mask[y0:y1, x0:x1] == instance).astype(np.uint8)
        # Half-pixel grid gives even one-pixel-wide fragments a real exterior.
        scaled = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        contour = joined_polygon(scaled)
        if contour is None or cv2.contourArea(contour) <= 0:
            raise ValueError(f"No usable polygon for visible instance: {instance}")
        polygon = (contour / 2 + [x0, y0]) / [width, height]
        if (polygon < 0).any() or (polygon >= 1).any():
            raise ValueError(f"Remapped instance polygon escaped crop: {instance}")
        rows.append((instance, class_id, polygon))
    return rows


def write_crop(item, stage):
    source = item["source"]
    _, frame, obj, window = item["choice"]
    image = PurePosixPath(frame["image"])
    if (
        image.parent != PurePosixPath("segment/images/train")
        or frame["instance_mask"] != f"masks/{image.name}"
    ):
        raise ValueError(f"Crop source is outside its approved train frame: {image}")
    raw_refs = {
        "rgb": frame["image"],
        "mask": frame["instance_mask"],
        "segment_label": f"segment/labels/train/{Path(frame['image']).stem}.txt",
    }
    raw = {
        kind: checked_bytes(child(source.root, name), source.hashes[name])
        for kind, name in raw_refs.items()
    }
    rgb_image = Image.open(BytesIO(raw["rgb"]))
    mask = np.asarray(Image.open(BytesIO(raw["mask"])))
    if (
        rgb_image.size != (WIDTH, HEIGHT)
        or rgb_image.mode != "RGB"
        or mask.shape != (HEIGHT, WIDTH)
    ):
        raise ValueError(f"Unexpected source RGB or mask dimensions: {frame['image']}")
    x0, y0, x1, y1 = window
    cropped = mask[y0:y1, x0:x1]
    rows = remap_instances(cropped, frame["objects"])
    if obj["instance_id"] not in {instance for instance, _, _ in rows}:
        raise ValueError("Crop lost its selected primary instance")
    if item["kind"] == "hard_negative" and any(cls == TARGET for _, cls, _ in rows):
        raise ValueError("Hard negative contains a visible M16 bolt")
    name = "m16crop-" + item["parent_id"]
    files = {
        "image": f"images/train/{name}.png",
        "label": f"labels/train/{name}.txt",
        "mask": f"masks/train/{name}.png",
    }
    rgb_image.crop(window).save(stage / files["image"])
    Image.fromarray(cropped.astype(np.uint16)).save(stage / files["mask"])
    (stage / files["label"]).write_text(
        "".join(
            f"{cls} " + " ".join(f"{coord:.8f}" for coord in polygon.ravel()) + "\n"
            for _, cls, polygon in rows
        )
    )
    return {
        "parent_id": item["parent_id"],
        "seed": source.record["seed"],
        "kind": item["kind"],
        "task_id": item["task_id"],
        "room": item["room"],
        "view": frame["view"],
        "role": frame["role"],
        "crop_xyxy": window,
        "selected_instance": obj["instance_id"],
        "instances": [
            {"id": instance, "class": CLASSES[cls]} for instance, cls, _ in rows
        ],
        "source": {
            kind: {"path": str(source.root / name), "sha256": source.hashes[name]}
            for kind, name in raw_refs.items()
        },
        "derived": {
            kind: {
                "path": path,
                "sha256": sha256((stage / path).read_bytes()).hexdigest(),
            }
            for kind, path in files.items()
        },
    }


def preserve_full_scene(stage, final, ssd, index):
    """Use isolated paths and label cache, pointing at verified read-only SSD bytes."""
    refs = json.loads(
        checked_bytes(ssd / "references.json", index["files"]["references.json"])
    )
    lookup = {(r["split"], r["name"]): r for r in refs}
    if len(lookup) != len(refs):
        raise ValueError("Duplicate frozen SSD frame")
    inventory = {}
    split_parents = {}
    for split in ("train", "val"):
        key = f"segment/{split}.txt"
        raw = checked_bytes(ssd / key, index["files"][key])
        if split == "val":
            (stage / "original-validation-list.txt").write_bytes(raw)
        paths = raw.decode().splitlines()
        names = [Path(path).name for path in paths]
        if len(names) != index["counts"][split] or len(names) != len(set(names)):
            raise ValueError(f"Frozen {split} image count changed")
        parents = Counter()
        for image in names:
            ref = lookup[split, image]
            parent = ref["parent_id"]
            if (
                index["parents"].get(parent) != split
                or parent in index["excluded_parent_ids"]
            ):
                raise ValueError(f"Unexpected {split} parent: {parent}")
            parents[parent] += 1
            paths_and_refs = [
                (f"images/{split}/{image}", ref["rgb"]),
                (f"labels/{split}/{Path(image).stem}.txt", ref["segment"]),
            ]
            for relative, file_ref in paths_and_refs:
                source = child(ssd, f"segment/{relative}")
                checked_bytes(source, file_ref["sha256"])
                (stage / relative).symlink_to(source)
                inventory[relative] = file_ref["sha256"]
        if set(parents.values()) != {6}:
            raise ValueError(f"Frozen {split} does not contain six views per parent")
        split_parents[split] = set(parents)
    validation_sha = sha256(
        json.dumps(sorted(split_parents["val"])).encode()
    ).hexdigest()
    if validation_sha != index["effective_validation_parent_sha256"]:
        raise ValueError("Full-scene validation parents changed")
    write_json(
        stage / "data.yaml",
        {
            "path": str(final),
            "train": "images/train",
            "val": "images/val",
            "names": list(CLASSES),
        },
    )
    return inventory, split_parents["train"]


def reuse_crops(source, receipt_sha, index, index_sha, builder_sha, protected, stage):
    manifest = json.loads(checked_bytes(source / "manifest.json", receipt_sha))
    if (
        manifest["schema"] != SCHEMA
        or manifest["mode"] != "portable_train_crops"
        or manifest["base_index_sha256"] != index_sha
        or manifest["crop_builder_sha256"] != builder_sha
        or manifest["effective_validation_parent_sha256"]
        != index["effective_validation_parent_sha256"]
        or manifest["protected_scored_seeds"] != sorted(protected)
    ):
        raise ValueError(
            "Portable crop manifest is incompatible with this frozen dataset"
        )
    files = manifest["files"]
    records = json.loads(checked_bytes(source / "crops.json", files["crops.json"]))
    seen = set()
    for record in records:
        parent, seed = record["parent_id"], record["seed"]
        if (
            parent in seen
            or index["parents"].get(parent) != "train"
            or parent in index["excluded_parent_ids"]
            or seed in protected
            or 900000 <= seed <= 900199
        ):
            raise ValueError(f"Invalid or protected portable crop parent: {parent}")
        seen.add(parent)
        stem = f"m16crop-{parent}"
        expected_paths = {
            "image": f"images/train/{stem}.png",
            "label": f"labels/train/{stem}.txt",
            "mask": f"masks/train/{stem}.png",
        }
        if record["derived"].keys() != expected_paths.keys():
            raise ValueError(f"Unexpected portable payloads: {parent}")
        for kind, relative in expected_paths.items():
            ref = record["derived"][kind]
            if ref["path"] != relative or ref["sha256"] != files[relative]:
                raise ValueError(f"Portable crop digest disagreement: {relative}")
            (stage / relative).write_bytes(
                checked_bytes(child(source, relative), files[relative])
            )
    if dict(Counter(row["kind"] for row in records)) != manifest["crop_counts"]:
        raise ValueError("Portable crop count differs from its receipt")
    return records, manifest


def build(args):
    if (
        not 16 <= args.min_side <= HEIGHT
        or args.positive_limit < 1
        or not (isfinite(args.negative_ratio) and args.negative_ratio > 0)
    ):
        raise ValueError("Invalid crop side, positive limit or negative ratio")
    sample = bool(args.sample_shard)
    portable = bool(args.crop_only)
    reuse = bool(args.reuse_crops)
    full = bool(args.ssd_root)
    if sum((sample, portable, full)) != 1 or (reuse and not full):
        raise ValueError(
            "Choose audit samples, a portable crop-only output, or a full SSD dataset"
        )
    if reuse != bool(args.crop_manifest_sha256) or (
        not reuse and not args.source_mount
    ):
        raise ValueError(
            "Supply the portable crop digest or the approved source mount as appropriate"
        )
    approval, index = open_inputs(args.approval, args.index, args.index_sha256)
    protected = {0, 1, 2, 3} | set(args.protected_seed)
    builder_sha = sha256(Path(__file__).read_bytes()).hexdigest()
    selected = None
    if not reuse:
        sources = source_records(
            approval, index, args.source_mount.resolve(), args.sample_shard, protected
        )
        selected = select_crops(
            sources, args.positive_limit, args.negative_ratio, args.min_side
        )
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".lock")
    lock.mkdir()
    try:
        if output.exists():
            raise FileExistsError(output)
        with tempfile.TemporaryDirectory(
            prefix=output.name + "-", dir=output.parent
        ) as temporary:
            stage = Path(temporary) / "dataset"
            folders = ["images/train", "labels/train", "masks/train"]
            if full:
                folders += ["images/val", "labels/val"]
            for folder in folders:
                (stage / folder).mkdir(parents=True)
            recipe = {
                "requested_positive_limit": args.positive_limit,
                "requested_negative_per_positive": args.negative_ratio,
                "min_side": args.min_side,
            }
            if reuse:
                records, portable_manifest = reuse_crops(
                    args.reuse_crops.resolve(),
                    args.crop_manifest_sha256,
                    index,
                    args.index_sha256,
                    builder_sha,
                    protected,
                    stage,
                )
                recipe = {key: portable_manifest[key] for key in recipe}
            else:
                records = [write_crop(item, stage) for item in selected]
            inventory = {}
            if full:
                inventory, train_parents = preserve_full_scene(
                    stage, output, args.ssd_root.resolve(), index
                )
                if not all(record["parent_id"] in train_parents for record in records):
                    raise ValueError(
                        "Crop parent missing from the frozen SSD training list"
                    )
            write_json(stage / "crops.json", records)
            inventory.update(
                {
                    str(path.relative_to(stage)): sha256(path.read_bytes()).hexdigest()
                    for path in sorted(stage.rglob("*"))
                    if path.is_file() and not path.is_symlink()
                }
            )
            counts = dict(Counter(record["kind"] for record in records))
            manifest = {
                "schema": SCHEMA,
                "mode": "audit_sample"
                if sample
                else ("portable_train_crops" if portable else "full_train_with_crops"),
                "approval_sha256": APPROVAL_SHA,
                "base_index_sha256": args.index_sha256,
                "crop_builder_sha256": builder_sha,
                "portable_crop_manifest_sha256": args.crop_manifest_sha256,
                "base_counts": index["counts"],
                "counts": {
                    "train": len(records) + (index["counts"]["train"] if full else 0),
                    "val": index["counts"]["val"] if full else 0,
                    "test": 0,
                },
                "crop_counts": counts,
                "intended_imgsz": 960,
                "effective_validation_parent_sha256": index[
                    "effective_validation_parent_sha256"
                ],
                "base_validation_list_sha256": index["files"]["segment/val.txt"],
                "source_mount_scope": approval["production_run_id"],
                "classes": list(CLASSES),
                **recipe,
                "protected_scored_seeds": sorted(protected),
                "protected_seed_interval": [900000, 900199],
                "sample_shards": args.sample_shard,
                "files": inventory,
            }
            write_json(stage / "manifest.json", manifest)
            checksum = sha256((stage / "manifest.json").read_bytes()).hexdigest()
            (stage / "manifest.sha256").write_text(checksum + "\n")
            stage.rename(output)
    finally:
        lock.rmdir()
    return {
        "output": str(output),
        "sha256": checksum,
        "crop_counts": counts,
        "mode": manifest["mode"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("approval", "index", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-mount", type=Path)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--crop-only", action="store_true")
    parser.add_argument("--reuse-crops", type=Path)
    parser.add_argument("--crop-manifest-sha256")
    parser.add_argument("--ssd-root", type=Path)
    parser.add_argument("--sample-shard", action="append", default=[])
    parser.add_argument("--protected-seed", type=int, action="append", default=[])
    parser.add_argument("--positive-limit", type=int, default=2000)
    parser.add_argument("--negative-ratio", type=float, default=0.5)
    parser.add_argument("--min-side", type=int, default=144)
    print(json.dumps(build(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
