"""Freeze class selection made on identical validation images for each segmenter."""

import json
import math
import shutil
from pathlib import Path

from .perception import CLASSES, sha
from .quality import is_sha256


def load_candidate(directory, name):
    root = Path(directory)
    item = json.loads((root / "candidate.json").read_text())
    export = item["export"]
    model = root / "model.onnx"
    size = export["input"]["shape"][-1]
    if (
        item.get("kind") != "segment"
        or item.get("status") != "RUNNABLE_CANDIDATE"
        or tuple(export["class_names"]) != CLASSES
        or export.get("status") != "PASS"
        or size not in (640, 960)
        or export["input"]["shape"] != [1, 3, size, size]
        or export["input"]["dtype"] != "float32"
        or not is_sha256(item["checkpoint_sha256"])
        or export["source_checkpoint_sha256"] != item["checkpoint_sha256"]
        or not sha(model) == item["onnx_sha256"] == export["onnx_sha256"]
    ):
        raise ValueError("Segmentation export does not match its frozen checkpoint")
    return model, {
        "file": f"{name}_mask.onnx",
        "imgsz": size,
        "checkpoint_sha256": item["checkpoint_sha256"],
        "dataset_sha256": export["snapshot_sha256"],
        "onnx_sha256": item["onnx_sha256"],
        "confidence": item["thresholds"]["object_confidence"],
        "iou": item["thresholds"]["nms_iou"],
    }


def verified_scores(path, model):
    report = json.loads(Path(path).read_text())
    rows = report["classes"]
    if (
        report["schema"] != "production-segmentation-per-class-v1"
        or report["source"] != "validator.metrics.seg.all_ap"
        or report["checkpoint_sha256"] != model["checkpoint_sha256"]
        or report["dataset_sha256"] != model["dataset_sha256"]
        or not is_sha256(report["validation_parent_sha256"])
        or report["images"] <= 0
        or [r["class_id"] for r in rows] != list(range(len(CLASSES)))
        or tuple(r["name"] for r in rows) != CLASSES
        or not all(
            r["ground_truth_instances"] > 0
            and math.isfinite(r["mask_ap50_95"])
            and 0 <= r["mask_ap50_95"] <= 1
            for r in rows
        )
    ):
        raise ValueError("Invalid checkpoint-specific class mask AP evidence")
    identity = (
        report["validation_parent_sha256"],
        report["images"],
        tuple(r["ground_truth_instances"] for r in rows),
        report["ultralytics"],
        report["torch"],
        report["device"],
    )
    return identity, {r["name"]: r["mask_ap50_95"] for r in rows}


def freeze_masks(weights, candidates, reports, fast_classes=None):
    sources = {
        name: load_candidate(directory, name) for name, directory in candidates.items()
    }
    if not reports and list(sources) == ["fast"] and fast_classes is None:
        path, model = sources["fast"]
        manifest = dict(
            model, schema="modular-fast-mask-optical-v1", classes=list(CLASSES)
        )
        if model["imgsz"] != 640:
            raise ValueError("Single fast-v1 receipt requires 640 input")
        shutil.copyfile(path, weights / model["file"])
        return manifest
    if set(reports) != set(sources):
        raise ValueError("Each routed head requires its own exact validation report")
    panels, scores = set(), {}
    for name, path in reports.items():
        panel, scores[name] = verified_scores(path, sources[name][1])
        panels.add(panel)
    if len(panels) != 1:
        raise ValueError("Cannot compare different validation panels or protocols")
    routes = {obj: max(sources, key=lambda name: scores[name][obj]) for obj in CLASSES}
    if fast_classes is not None:
        fast_classes = set(fast_classes)
        if (
            set(sources) != {"fast", "main"}
            or not fast_classes
            or fast_classes - set(CLASSES)
        ):
            raise ValueError(
                "Fixed fast/main routing requires known classes and two validated heads"
            )
        routes = {obj: "fast" if obj in fast_classes else "main" for obj in CLASSES}
    models = {}
    for name in sorted(set(routes.values())):
        path, models[name] = sources[name]
        dest = weights / models[name]["file"]
        shutil.copyfile(path, dest)
        if sha(dest) != models[name]["onnx_sha256"]:
            raise ValueError("Segmentation weights changed during export")
    return {
        "schema": "modular-class-routed-masks-v2",
        "classes": list(CLASSES),
        "routes": routes,
        "selection": "specified_class_routes"
        if fast_classes is not None
        else "highest_class_mask_ap",
        "models": models,
        "validation_parent_sha256": panels.pop()[0],
        "mask_ap50_95": scores,
        "validation_reports_sha256": {
            name: sha(path) for name, path in reports.items()
        },
    }
