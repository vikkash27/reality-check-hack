"""Verify Isaac camera outputs against native labels and export detector-ready manifests."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROLES = ("wrist", "left", "right")
PHASES = ("images", "goal")
STYLES = ("matte", "metal")
FOREGROUND = ("m24", "m36", "decoy")


def pixels(blob, shape):
    array = np.asarray(Image.open(BytesIO(blob)))
    if array.shape != shape or array.dtype != np.uint8:
        raise ValueError(f"Unexpected image mode or shape: {array.shape}, {array.dtype}")
    return array


def check_file(blob, expected):
    key = sha256(blob).hexdigest()
    if key != expected:
        raise ValueError("Camera sample checksum mismatch")
    return key


def summarize(mask, classes):
    truth = {}
    for label in FOREGROUND:
        y, x = np.nonzero(mask == classes.index(label))
        truth[label] = dict(pixels=len(y), bbox_xyxy=(
            [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1] if len(y) else None))
    return truth


def save_index(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def verify(pack, render_bundle, output):
    meta = json.loads((pack / "manifest.json").read_text())
    if tuple(meta["roles"]) != ROLES or meta["size"] != [640, 360]:
        raise ValueError("Unexpected camera contract")
    cases = {case["parent"]: case for case in meta["cases"]}
    classes = meta["classes"]
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("jpeg", "masks"):
        (output / folder).mkdir()
    rows, native = defaultdict(list), []
    stats = defaultdict(Counter)
    all_ious, all_rgb_diffs, agreement = [], [], []
    expected_keys = {(parent, style) for parent in cases for style in STYLES}
    with ZipFile(render_bundle) as bundle:
        index = json.loads(bundle.read("index.json"))
        captures = {(row["parent"], row["appearance"]): row for row in index["records"]}
        if index["shard"] != meta["shard"] or expected_keys != captures.keys() or len(captures) != len(index["records"]):
            raise ValueError("Captured shard, layouts or appearance pairs differ from the manifest")
        for parent, case in cases.items():
            common = {key: case[key] for key in ("parent", "split", "size", "room", "spec", "state",
                                                "proprio", "instruction", "physical", "cameras")}
            native_row = dict(common, parts=case["parts"], renderer="mujoco", action_training_eligible=False)
            variants = {style: dict(common, renderer="isaac-sim-6.2", appearance=style, action_training_eligible=False,
                                    parts={k: {**part, "pixels": {}} for k, part in case["parts"].items()},
                                    image_labels={}, masked={}) for style in STYLES}
            for phase in PHASES:
                native_row[phase] = {}
                for row in variants.values():
                    row[phase], row["image_labels"][phase], row["masked"][phase] = {}, {}, {}
                for role in ROLES:
                    native_path = case["native"][phase][role]
                    jpeg = (pack / native_path).read_bytes()
                    digest = check_file(jpeg, meta["files"][native_path])
                    (output / f"jpeg/{digest}.jpg").write_bytes(jpeg)
                    native_row[phase][role] = digest
                    ref_path = f"reference_{case['phases'][phase]}_{role}.png"
                    blob = (pack / ref_path).read_bytes()
                    check_file(blob, meta["files"][ref_path])
                    reference = pixels(blob, (360, 640))
                    compared = []
                    for style, row in variants.items():
                        view = captures[parent, style]["phases"][phase][role]
                        expected = f"{parent}/{style}/{phase}/{role}"
                        descriptors = [view["rgb"], view["class"]]
                        if [d["path"] for d in descriptors] != [expected + "_rgb.jpg", expected + "_class.png"]:
                            raise ValueError("Unexpected camera member path")
                        jpeg, png = [bundle.read(d["path"]) for d in descriptors]
                        rgb, mask = pixels(jpeg, (360, 640, 3)), pixels(png, (360, 640))
                        if int(mask.max()) >= len(classes):
                            raise ValueError("Mask contains an unknown semantic ID")
                        rgb_key, mask_key = [check_file(b, d["sha256"]) for b, d in zip((jpeg, png), descriptors)]
                        (output / f"jpeg/{rgb_key}.jpg").write_bytes(jpeg)
                        (output / f"masks/{mask_key}.png").write_bytes(png)
                        row[phase][role], row["masked"][phase][role] = rgb_key, mask_key
                        truth = summarize(mask, classes)
                        row["image_labels"][phase][role] = truth
                        if phase == "images":
                            for label in FOREGROUND:
                                row["parts"][label]["pixels"][role] = truth[label]["pixels"]
                        for label in FOREGROUND:
                            pred = mask == classes.index(label)
                            original = reference == classes.index(label)
                            intersection, union = int((pred & original).sum()), int((pred | original).sum())
                            counter = stats[phase, role, label]
                            counter["intersection"] += intersection
                            counter["union"] += union
                            counter["both_absent"] += int(union == 0)
                            if union >= 25:
                                all_ious.append(intersection / union)
                        compared.append((rgb, mask))
                    (matte, matte_mask), (metal, metal_mask) = compared
                    agreement.append(float(np.mean(matte_mask == metal_mask)))
                    all_rgb_diffs.append(float(np.abs(matte.astype(np.int16) - metal).mean()))
            native.append(native_row)
            rows[case["split"]].extend(variants.values())
    label_iou = {"/".join(key): c["intersection"] / c["union"] for key, c in sorted(stats.items()) if c["union"]}
    if not all_ious or min(all_ious) < .85 or min(agreement) < .995 or min(all_rgb_diffs) < 2:
        raise ValueError(f"Renderer parity failed: min IoU {min(all_ious, default=0):.4f}, "
                         f"semantic agreement {min(agreement):.4f}, RGB change {min(all_rgb_diffs):.2f}")
    for split, subset in rows.items():
        save_index(output / f"{split}.json", dict(runtime=meta["runtime"], shard=meta["shard"], classes=classes,
                                                   appearances=index["appearances"], rows=subset))
    save_index(output / "native.json", dict(runtime=meta["runtime"], shard=meta["shard"], rows=native))
    coverage, visibility = Counter(), Counter()
    for row in native:
        label = f"m{row['size']}"
        target = row["parts"][label]
        posture = "flat" if target["flat"] else "edge"
        coverage[f"{row['split']}/{label}/{posture}"] += 1
        for role, count in target["pixels"].items():
            bucket = "zero" if count == 0 else "1-24" if count < 25 else "25+"
            visibility[f"{role}/{bucket}"] += 1
    summary = dict(shard=meta["shard"], parents=len(native), split_counts=meta["split_counts"],
                   unique_reset_states=len({row["state"] for row in native}), coverage=dict(coverage),
                   target_visibility=dict(visibility), appearances=2, paired_observations=len(captures),
                   rgb_files=6 * len(captures), mask_files=6 * len(captures),
                   source_manifest_sha256=sha256((pack / "manifest.json").read_bytes()).hexdigest(),
                   sample_archive_sha256=sha256(render_bundle.read_bytes()).hexdigest(),
                   median_roi_iou=float(np.median(all_ious)), minimum_roi_iou=min(all_ious), iou=label_iou,
                   min_material_mask_agreement=min(agreement), mean_rgb_change=float(np.mean(all_rgb_diffs)),
                   min_rgb_change=min(all_rgb_diffs), action_training_eligible=False)
    if summary["unique_reset_states"] != len(native):
        raise ValueError("Duplicate native reset across parent IDs")
    save_index(output / "validation.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "bundle", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.pack, args.bundle, args.output), indent=2))
