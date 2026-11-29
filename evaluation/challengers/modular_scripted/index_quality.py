"""Validate B's native certified image-index, epoch and optimizer receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .quality import METRIC_GATES, PACK_REVISION, _positive, is_sha256

APPROVAL_SHA256 = "9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd"
SCHEMA = "modular-certified-image-index-v1"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validated_epoch(kind, candidate, epoch_rows):
    epoch = candidate["epoch"]
    measured = candidate.get("measured_epoch") or {}
    matching = [
        row
        for line in epoch_rows.splitlines()
        if line.strip()
        if (row := json.loads(line)).get("epoch") == epoch
    ]
    if (
        type(epoch) is not int
        or epoch < 1
        or measured.get("epoch") != epoch
        or measured.get("validation_ran") is not True
        or measured.get("validation_epoch") != epoch
        or measured.get("nonfinite_metrics") != {}
        or matching != [measured]
        or measured.get("checkpoint_sha256") != candidate["checkpoint_sha256"]
    ):
        raise ValueError(
            f"{kind}: checkpoint has no matching validation in its own epoch"
        )
    metric, threshold = METRIC_GATES[kind]
    score = measured["metrics"].get(metric)
    if not _positive(score) or not threshold < score <= 1.0:
        raise ValueError(
            f"{kind} requires {metric} > {threshold:.2f}; measured {score!r}"
        )
    return metric, score


def index_result(kind, inputs, approval_raw, model):
    """Derive one head's admission directly from original B/A artifact bytes."""
    approval = json.loads(approval_raw)
    if (
        digest(approval_raw) != APPROVAL_SHA256
        or approval.get("participant_revision") != PACK_REVISION
        or approval.get("eligible") is not True
        or approval.get("status") != "APPROVED"
    ):
        raise ValueError(
            "Certified image index requires the original approved source receipt"
        )
    index = json.loads(inputs["index"])
    parents = json.loads(inputs["parents"])
    index_sha = digest(inputs["index"])
    roster_sha = digest(inputs["parents"])
    if not isinstance(parents, list) or not parents or parents != sorted(set(parents)):
        raise ValueError("Invalid certified validation parent roster")
    active = sorted(set(parents) - set(index.get("excluded_parent_ids", [])))
    active_sha = digest(json.dumps(active).encode())
    files = index["files"]
    counts = index["counts"]
    if (
        index.get("schema") != SCHEMA
        or index.get("approval_sha256") != APPROVAL_SHA256
        or index.get("source_counts", {}).get("train") != approval["counts"]["train"]
        or index.get("source_counts", {}).get("val") != approval["counts"]["val"]
        or sorted(s["manifest_sha256"] for s in index["sources"])
        != sorted(s["manifest_sha256"] for s in approval["shards"])
        or index.get("validation_parent_sha256") != roster_sha
        or files.get("validation_parents.json") != roster_sha
        or index.get("effective_validation_parent_sha256") != active_sha
        or any(index["parents"].get(parent) != "val" for parent in parents)
        or type(counts.get("val")) is not int
        or counts["val"] != 6 * len(active)
        or counts["val"] <= 0
        or counts.get("train", 0) <= 0
        or not all(
            is_sha256(files.get(f))
            for f in (
                "references.json",
                "segment/train.txt",
                "pose/train.txt",
                "segment/val.txt",
                "pose/val.txt",
            )
        )
    ):
        raise ValueError(
            "Certified sources, validation parents or active image lists disagree"
        )

    candidate = json.loads(inputs["candidate"])
    export = candidate["export"]
    measured = candidate["measured_epoch"]
    train = json.loads(inputs["training"])
    launch = json.loads(inputs["launch"])
    job = candidate["job_id"]
    epoch = candidate["epoch"]
    checkpoint = candidate["checkpoint_sha256"]
    onnx = candidate["onnx_sha256"]
    if (
        candidate.get("schema") != "modular-perception-candidate-v1"
        or candidate.get("status") != "RUNNABLE_CANDIDATE"
        or candidate.get("kind") != kind
        or export.get("task") != kind
        or export.get("production_eligible") is not True
        or export.get("status") != "PASS"
        or not is_sha256(checkpoint)
        or not is_sha256(onnx)
        or model["source_checkpoint_sha256"] != checkpoint
        or model["sha256"] != onnx
        or export.get("onnx_sha256") != onnx
        or export.get("source_checkpoint_sha256") != checkpoint
        or export.get("snapshot_sha256") != index_sha
        or model["snapshot_sha256"] != index_sha
        or export.get("early_epoch") != epoch
        or export.get("training_manifest") != train
        or train.get("kind") != kind
        or train.get("schema") != "modular-perception-training-v1"
        or train.get("dataset_counts") != counts
        or train.get("dataset_sha256") != index_sha
        or launch.get("kind") != kind
        or launch.get("job_id") != job
        or Path(launch["output"]).name != job
        or launch.get("index_sha256") != index_sha
        or launch.get("counts") != counts
        or launch.get("epochs") != train.get("epochs")
        or Path(export["source_checkpoint"])
        != Path(launch["output"]) / "weights" / f"epoch{epoch - 1}.pt"
        or not isinstance(measured, dict)
        or measured.get("dataset_sha256") != index_sha
        or measured.get("world_size") != train.get("world_size")
    ):
        raise ValueError(
            f"{kind}: candidate, run, model and same-epoch validation must agree"
        )
    metric, score = validated_epoch(kind, candidate, inputs["epochs"])
    ranks = [json.loads(raw) for name, raw in inputs.items() if name.startswith("rank")]
    world = train["world_size"]
    if (
        type(world) is not int
        or world <= 0
        or sorted(r["rank"] for r in ranks) != list(range(world))
        or any(
            r.get("world_size") != world
            or r.get("backward_observed") is not True
            or not _positive(r.get("optimizer_updates"))
            or not _positive(r.get("parameter_delta_abs_max"))
            for r in ranks
        )
    ):
        raise ValueError(
            f"{kind}: missing nonzero optimizer update from this training run"
        )
    return {
        "schema": SCHEMA,
        "job_id": job,
        "epoch": epoch,
        "metric": metric,
        "score": score,
        "index_sha256": index_sha,
        "checkpoint_sha256": checkpoint,
        "onnx_sha256": onnx,
        "approval_sha256": APPROVAL_SHA256,
        "validation_parent_sha256": roster_sha,
        "effective_validation_parent_sha256": active_sha,
        "references_sha256": files["references.json"],
        "image_lists": {
            f: files[f]
            for f in (
                "segment/train.txt",
                "pose/train.txt",
                "segment/val.txt",
                "pose/val.txt",
            )
        },
        "counts": counts,
    }


def require_matching_heads(results):
    for key in (
        "approval_sha256",
        "validation_parent_sha256",
        "effective_validation_parent_sha256",
        "references_sha256",
        "image_lists",
        "counts",
    ):
        if results["segment"][key] != results["pose"][key]:
            raise ValueError(f"Trained heads have different certified data: {key}")


def verify_mounted_index(root, manifest):
    auth = manifest["validation_certificate"]
    approval = read_proof(root, auth)
    results = {}
    for kind in METRIC_GATES:
        stored = manifest["validation"][kind]
        inputs = {
            name: read_proof(root, record) for name, record in stored["inputs"].items()
        }
        results[kind] = index_result(kind, inputs, approval, manifest[kind])
        if {k: v for k, v in stored.items() if k != "inputs"} != results[kind]:
            raise ValueError(
                f"Mounted {kind} validation disagrees with original receipts"
            )
    require_matching_heads(results)


def read_proof(root, record):
    path = (root / record["file"]).resolve()
    if not path.is_relative_to(root) or not is_sha256(record["sha256"]):
        raise ValueError("Invalid native training proof reference")
    raw = path.read_bytes()
    if digest(raw) != record["sha256"]:
        raise ValueError(f"Changed native training proof: {path.name}")
    return raw
