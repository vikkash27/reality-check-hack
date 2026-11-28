"""Consolidate matched release, split and action-window evidence for the data handoff."""

import argparse
import base64
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data_pipeline.nut_teacher.common import ROLES, SIZES, dump, sha
from evaluation.challengers.fastener_goals.benchmark import encoded_digest
from training.transfer_data_audit import audit, digest, view_key


def current_inputs(manifest, include):
    inputs = set()
    for row in json.loads(manifest.read_text())["windows"]:
        if include(row):
            with np.load(manifest.parent / row["file"], allow_pickle=False) as arr:
                inputs.add((*view_key(arr, "images."), digest(arr["state"])))
    return inputs


def public_hash(folder):
    groups = [
        {
            r: base64.b64encode((folder / f"{name}-{r}.jpg").read_bytes()).decode()
            for r in ROLES
        }
        for name in ("0", "goal")
    ]
    return encoded_digest(groups)


def joined(root):
    paired = json.loads((root / "release_comparison.json").read_text())
    teacher = json.loads((root / "windows/manifest.json").read_text())["source"][
        "episodes"
    ]
    arms = paired["arms"]
    rows = []
    for a, b in zip(arms["baseline"]["rows"], arms["candidate"]["rows"], strict=True):
        if a != b:
            raise ValueError("Expected identical release records on this panel")
        seed, size = a["seed"], a["size"]
        ep = teacher[f"dex11-{seed}/m{size}"]
        wire_hash = public_hash(root / "episodes" / str(seed) / str(size) / "jpeg")
        if (ep["initial"]["physics"], wire_hash, ep["instruction"]) != (
            a["reset"],
            a["images"],
            a["instruction"],
        ):
            raise ValueError("Teacher and release did not see identical resets")
        rows.append(
            {
                "seed": seed,
                "size": size,
                "m24_asset": a["geometry"],
                "reset": a["reset"],
                "images": wire_hash,
                "instruction": a["instruction"],
                "release_score": a["score"],
                "release_success": a["success"],
                "release_prediction": a["selected"],
                "release_reason": a["reason"],
                "release_bilateral_samples": a["bilateral_samples"],
                "release_lift_mm": a["max_bilateral_lift_mm"],
                "release_stop": a["stop"],
                "release_clamps": a["clamps"],
                "release_applied_sha256": a["applied_sha256"],
                "teacher_status": ep["selection"]["status"],
                "teacher_prediction": ep["selection"].get("predicted"),
                "teacher_score": ep["score"],
                "teacher_admitted": ep["admitted"],
                "teacher_windows": ep["windows"],
            }
        )
    counts = {
        str(size): {
            "release_success": sum(
                r["release_success"] for r in rows if r["size"] == size
            ),
            "teacher_success": sum(
                r["teacher_admitted"] for r in rows if r["size"] == size
            ),
            "trials": sum(r["size"] == size for r in rows),
        }
        for size in SIZES
    }
    return {
        "panel_sha256": paired["panel_sha256"],
        "raw_sha256": sha(root / "release_comparison.json"),
        "matched_reset_and_six_wire_views": len(rows),
        "counts": counts,
        "rows": rows,
    }


def run(root, shared):
    paths = [root / "windows/manifest.json", root / "chamfers/windows/manifest.json"]
    windows = audit(paths)
    for row, relative in zip(
        windows["sources"],
        ("windows/manifest.json", "chamfers/windows/manifest.json"),
        strict=True,
    ):
        row["manifest"] = relative
    inputs = set.union(
        *(current_inputs(path, lambda row: row["split"] == "train") for path in paths)
    )
    validation = {}
    for rel in (
        "flux-lead-data/windows-v1/manifest.json",
        "flux-lead-data/pilot100/windows-v2/manifest.json",
        "flux-lead-data/size-pilot/windows/manifest.json",
    ):
        path = shared / rel
        excluded = current_inputs(path, lambda row: row["split"] != "train")
        overlap = len(inputs & excluded)
        if overlap:
            raise ValueError("New training input overlaps archived validation")
        validation[rel] = {
            "sha256": sha(path),
            "nontraining_inputs": len(excluded),
            "overlap": overlap,
        }

    comparison = json.loads((root / "release_comparison.json").read_text())
    release = {
        arm: {k: v for k, v in record.items() if k != "rows"}
        for arm, record in comparison["arms"].items()
    }
    cross = json.loads((root / "chamfers/teacher_crossover.json").read_text())
    for row in cross["rows"]:
        row["source_start"] = row["source_start"]["m24"]
    metrics = {}
    for geometry in cross["geometry"]:
        rows = [r for r in cross["rows"] if r["part"] == geometry]
        metrics[geometry] = {
            "trials": len(rows),
            "success": sum(r["success"] for r in rows),
            "scored_seeds": [r["seed"] for r in rows if r["success"]],
            "abstentions": dict(Counter(r["reason"] for r in rows if r["reason"])),
        }
    cross["by_geometry"] = metrics
    return {
        "calibration": comparison["calibration_digest"],
        "pack": comparison["pack"],
        "releases": release,
        "split": "train",
        "release_records_identical": True,
        "bank": {"stock": joined(root), "chamfers": joined(root / "chamfers")},
        "train_windows": windows,
        "archived_nontraining_inputs": validation,
        "crossover": cross,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "shared", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output")
    dump(args.out, run(args.root, args.shared))
