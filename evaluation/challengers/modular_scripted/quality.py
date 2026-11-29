"""Production validation admission shared by the packager and entrant loader."""

from __future__ import annotations

import hashlib
import json
import math

METRIC_GATES = {
    "segment": ("metrics/mAP50(M)", 0.70),
    "pose": ("metrics/mAP50(P)", 0.60),
}
PACK_REVISION = "60b22acaa2deda6b93b18d8af04e178f62a7c561"


def is_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def verify_validation_certificate(certificate):
    count = certificate.get("counts", {}).get("val")
    if (
        certificate.get("schema") != "modular-production-certificate-v1"
        or certificate.get("status") != "CERTIFIED"
        or certificate.get("smoke_only", False) is not False
        or certificate.get("participant_revision") != PACK_REVISION
        or not is_sha256(certificate.get("snapshot_sha256"))
        or not is_sha256(certificate.get("approval_sha256"))
        or type(count) is not int
        or count <= 0
    ):
        raise ValueError("Expected a pinned, certified production held-out snapshot")
    return count


def validation_result(kind, evidence, training_proof, certificate, model):
    """Adapt B's checkpoint wrapper or an independent held-out evaluator report."""
    checkpoint = model["source_checkpoint_sha256"]
    training_snapshot = model["snapshot_sha256"]
    validation_snapshot = certificate["snapshot_sha256"]
    heldout = verify_validation_certificate(certificate)
    ranks = training_proof.get("rank_proofs", ())
    if (
        not is_sha256(checkpoint)
        or not is_sha256(training_snapshot)
        or training_proof.get("status") != "PASS"
        or training_proof.get("kind") != kind
        or training_proof.get("smoke", False) is not False
        or training_proof.get("pilot_smoke_only") is not False
        or training_proof.get("snapshot_sha256") != training_snapshot
        or not ranks
        or any(
            rank.get("backward_observed") is not True
            or not _positive(rank.get("optimizer_updates"))
            or not _positive(rank.get("parameter_delta_abs_max"))
            for rank in ranks
        )
    ):
        raise ValueError(f"{kind} lacks verified non-smoke optimizer update proof")

    if evidence == training_proof:
        row = evidence.get("metrics", {})
        if (
            row.get("checkpoint_sha256") != checkpoint
            or row.get("dataset_sha256") != validation_snapshot
            or training_snapshot != validation_snapshot
            or row.get("nonfinite_metrics") != {}
        ):
            raise ValueError(
                f"{kind} epoch metric does not bind this checkpoint and held-out split"
            )
        metrics = row.get("metrics", {})
    else:
        if (
            evidence.get("immutable_models", {}).get(kind) != checkpoint
            or evidence.get("snapshot_sha256") != validation_snapshot
            or evidence.get("counts") != certificate["counts"]
            or (
                "immutable_onnx_models" in evidence
                and evidence["immutable_onnx_models"].get(kind)
                != model.get("onnx_sha256", model.get("sha256"))
            )
        ):
            raise ValueError(
                f"{kind} evaluator did not validate this exact checkpoint and held-out split"
            )
        metrics = evidence.get(
            "raw_mask_metrics" if kind == "segment" else "raw_pose_metrics", {}
        )
    metric, threshold = METRIC_GATES[kind]
    score = metrics.get(metric)
    if not _positive(score) or not threshold < score <= 1.0:
        raise ValueError(
            f"{kind} requires {metric} > {threshold:.2f}; measured {score!r}"
        )

    return {
        "schema": "modular-perception-validation-v1",
        "status": "PASS",
        "task": kind,
        "split": "val",
        "production_eligible": True,
        "source_checkpoint_sha256": checkpoint,
        "training_snapshot_sha256": training_snapshot,
        "validation_snapshot_sha256": validation_snapshot,
        "evaluated_images": heldout,
        "certified_heldout_images": heldout,
        "metrics": {metric: score},
    }


def _read_verified_json(root, filename, digest):
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not is_sha256(digest):
        raise ValueError("Invalid validation evidence path or digest")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Validation evidence changed after packaging: {filename}")
    return json.loads(raw)


def verify_weight_validation(root, manifest):
    """Rebuild both quality records from the exact mounted upstream proofs."""
    authorization = manifest.get("validation_certificate")
    validation = manifest.get("validation")
    if not authorization or not validation:
        raise ValueError(
            "Trained entrant requires both certified production quality proofs"
        )
    for kind in METRIC_GATES:
        head_authorization = manifest.get("validation_certificates", {}).get(
            kind, authorization
        )
        certificate = _read_verified_json(
            root, head_authorization["file"], head_authorization["sha256"]
        )
        if (
            certificate.get("snapshot_sha256") != head_authorization["snapshot_sha256"]
            or verify_validation_certificate(certificate)
            != head_authorization["heldout_images"]
        ):
            raise ValueError(
                "Mounted validation certificate does not match the entrant manifest"
            )
        record = validation[kind]
        raw = _read_verified_json(
            root, record["receipt_file"], record["receipt_sha256"]
        )
        proof = _read_verified_json(
            root, record["training_proof_file"], record["training_proof_sha256"]
        )
        derived = validation_result(kind, raw, proof, certificate, manifest[kind])
        if any(record.get(key) != value for key, value in derived.items()):
            raise ValueError(
                f"Mounted {kind} validation metrics do not match the entrant manifest"
            )
