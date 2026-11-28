"""Publish replay-backed evidence and reimport exact, source-bound review decisions."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

GATES = {"imitation", "critic_recovery", "manual_review", "excluded"}
DIGEST = re.compile(r"[0-9a-f]{64}")
SCHEMA = "native-practice-review/v1"


def encode(value):
    return (
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value, *, immutable=True):
    payload = encode(value)
    if immutable and path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Immutable artifact conflict at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".review.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def validate(row):
    if not DIGEST.fullmatch(row["episode_hash"]) or (
        row["action_hash"] is not None and not DIGEST.fullmatch(row["action_hash"])
    ):
        raise ValueError("Invalid episode/action digest")
    if (
        row["gate"] not in GATES
        or not row["reasons"]
        or not row["family"]
        or not row["stage"]
    ):
        raise ValueError("Missing review gate, family, stage or evidence reason")
    if row["gate"] == "imitation" and (
        row["split"] != "train" or not row["action_hash"]
    ):
        raise ValueError(
            "Imitation admission needs train provenance and applied actions"
        )
    if row["gate"] != "excluded" and row["split"] not in {
        "train",
        "dev",
        "development",
        "validation",
    }:
        raise ValueError("Unknown or sealed split")


def make_export(manifest):
    return {
        "schema": SCHEMA,
        "manifest_hash": digest(manifest),
        "rows": [
            {
                "episode_hash": row["episode_hash"],
                "action_hash": row["action_hash"],
                "record_hash": digest(row),
                "decision": "keep",
                "reviewer": "native-auto/v1",
                "annotations": [],
            }
            for row in manifest["episodes"]
        ],
    }


def reconcile(manifest, export):
    if export["schema"] != SCHEMA or export["manifest_hash"] != digest(manifest):
        raise ValueError("Review refers to a different manifest")
    by_id = {row["episode_hash"]: row for row in manifest["episodes"]}
    results = []
    for review in export["rows"]:
        row = by_id.pop(review["episode_hash"], None)
        if (
            row is None
            or review["record_hash"] != digest(row)
            or review["action_hash"] != row["action_hash"]
        ):
            raise ValueError("Repeated, missing or altered episode/action binding")
        decision = review["decision"]
        if (
            decision not in {"keep", "hold", "exclude"}
            or not isinstance(review["reviewer"], str)
            or not review["reviewer"].strip()
        ):
            raise ValueError("Unknown review decision or empty reviewer")
        annotations = review["annotations"]
        if not isinstance(annotations, list):
            raise ValueError("Annotations must be a list")
        for label in annotations:
            if (
                not isinstance(label.get("field"), str)
                or not label["field"].strip()
                or label.get("provenance") not in {"measured", "inferred", "unknown"}
                or label.get("confidence") not in {"high", "medium", "low", "unknown"}
                or not isinstance(label.get("source"), str)
                or not label["source"].strip()
                or "value" not in label
                or (label["provenance"] == "unknown") != (label["value"] is None)
            ):
                raise ValueError(
                    "Review annotation needs a value, provenance, confidence and source"
                )
        gate = row["gate"]
        if decision == "exclude":
            gate = "excluded"
        elif decision == "hold" and gate != "excluded":
            gate = "manual_review"
        results.append(
            {
                "episode_hash": row["episode_hash"],
                "action_hash": row["action_hash"],
                "gate": gate,
                "split": row["split"],
                "family": row["family"],
                "stage": row["stage"],
                "reasons": row["reasons"],
                "source_role": row.get("source_role"),
                "source_privilege": row.get("source_privilege"),
                "review_origin": "automatic"
                if review["reviewer"] == "native-auto/v1"
                else "attributed_private_review",
                "review": review,
            }
        )
    if by_id:
        raise ValueError("Review omits episodes")
    return sorted(results, key=lambda r: r["episode_hash"])


def batch(root, records, sources, review_file=None):
    rows = {}
    for record in records:
        validate(record)
        key = record["episode_hash"]
        if rows.setdefault(key, record) != record:
            raise ValueError("Conflicting evidence for the same episode")
    if not rows:
        raise ValueError("No completed practice episodes discovered")
    manifest = {
        "schema": SCHEMA,
        "sources": sources,
        "episodes": [rows[key] for key in sorted(rows)],
    }
    batch_id = digest(manifest)
    directory = root / "batches" / batch_id
    with locked(root):
        # A batch is published only after every immutable component is present.
        write(directory / "manifest.json", manifest)
        proposal = make_export(manifest)
        write(directory / "review-export.json", proposal)
        export = read(review_file or directory / "review-export.json")
        feedback = reconcile(read(directory / "manifest.json"), export)
        revision = digest(export)
        destination = directory / "reviews" / revision
        write(destination / "review.json", export)
        write(destination / "feedback.json", feedback)
        if read(destination / "feedback.json") != feedback:
            raise ValueError("Persisted feedback differs from the accepted review")
        counts = Counter(r["gate"] for r in feedback)
        group_counts = Counter((r["family"], r["stage"], r["gate"]) for r in feedback)
        reasons = Counter(reason for r in feedback for reason in r["reasons"])
        receipt = {
            "schema": SCHEMA,
            "batch_id": batch_id,
            "review_revision": revision,
            "manifest": str(directory / "manifest.json"),
            "export": str(directory / "review-export.json"),
            "feedback": str(destination / "feedback.json"),
            "episodes": len(rows),
            "counts": {gate: counts[gate] for gate in sorted(GATES)},
            "family_stage": [
                {"family": f, "stage": s, "gate": g, "count": n}
                for (f, s, g), n in sorted(group_counts.items())
            ],
            "gate_reasons": dict(reasons),
            "round_trip": {
                "transport": "private_json",
                "expected": len(rows),
                "matched": len(feedback),
                "manifest_sha256": batch_id,
                "review_sha256": revision,
                "feedback_sha256": digest(feedback),
            },
        }
        write(destination / "receipt.json", receipt)
        # Explicit reimports can update decisions. Re-running discovery alone
        # must never replace an adjudicated batch with automatic prelabels.
        current = directory / "receipt.json"
        if review_file or not current.exists():
            write(current, receipt, immutable=False)
        return read(current)
