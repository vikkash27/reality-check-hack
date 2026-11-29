"""Compose the frozen submitted policy with this lane's participant-only changes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .quality import is_sha256, validation_result, verify_validation_certificate

BASELINE = "c11228afb56e525935cc41873a57bb8172a947c1"
LOCKED_MOTION = "753637115dd28c9a50d810723d1a7d83cf37e991"
ROOT = Path(__file__).resolve().parents[3]
PARTICIPANT_FILES = (
    "__init__.py",
    "policy.py",
    "safety.py",
    "reacquire.py",
    "perception.py",
    "quality.py",
    "servo.py",
)
TRAINED_FILES = (
    "__init__.py",
    "generic_policy.py",
    "generic_skills.py",
    "index_quality.py",
    "goal_assignment.py",
    "locked_primitives.py",
    "perception.py",
    "quality.py",
    "safety.py",
    "servo.py",
)
TRAINED_ENTRY = "modular_scripted.generic_policy:TrainedGenericPolicy"
OPTICAL_ENTRY = "modular_scripted.optical_policy:OpticalGenericPolicy"
OPTICAL_FILES = (*TRAINED_FILES, "optical_perception.py", "optical_policy.py")


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_revision(repo, revision):
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"],
        text=True,
    ).strip()


def _stage_participant(participant, repo, commit, files, entry_point):
    support = subprocess.check_output(
        ["git", "-C", str(repo), "archive", LOCKED_MOTION]
    )
    with tarfile.open(fileobj=io.BytesIO(support)) as archive:
        archive.extractall(participant, filter="data")
    package = participant / "modular_scripted"
    package.mkdir()
    for name in files:
        source = "evaluation/challengers/modular_scripted/" + name
        (package / name).write_bytes(
            subprocess.check_output(
                ["git", "-C", str(repo), "show", f"{commit}:{source}"]
            )
        )
    _json(
        participant / "manifest.json",
        {
            "schema_version": 3,
            "contract": "v0",
            "entry_point": entry_point,
        },
    )


def _capsule_files(stage):
    return {
        path.relative_to(stage).as_posix(): _sha(path)
        for path in sorted(stage.rglob("*"))
        if path.is_file()
    }


def _copy_locked_assets(directory, stage):
    from .locked_primitives import ASSET_HASHES, require_frozen_assets

    directory = Path(directory)
    require_frozen_assets(directory)
    for filename in ASSET_HASHES:
        shutil.copyfile(directory / filename, stage / filename)


def _anchors(fixture_spec):
    """Match the ordered public geometry used by the training label writer."""
    from .perception import KEYPOINT_NAMES

    spec = json.loads(Path(fixture_spec).read_text())
    block, tray = spec["block"], spec["tray"]

    def corners(x, y, z):
        return [[x[0], y[0], z], [x[1], y[0], z], [x[1], y[1], z], [x[0], y[1], z]]

    names = [f"block_top_{i}" for i in range(4)]
    points = corners(block["x"], block["y"], block["top_z"])
    for group in ("bores", "hex_pockets"):
        for feature in sorted(spec[group], key=lambda value: value["id"]):
            names.append(feature["id"])
            points.append([*feature["xy"], block["top_z"]])
    names.extend(f"tray_inner_{i}" for i in range(4))
    points.extend(corners(tray["inner_x"], tray["inner_y"], tray["wall_top_z"]))
    if tuple(names) != KEYPOINT_NAMES:
        raise ValueError("Fixture spec geometry and keypoint order disagree")
    return [[value / 1000 for value in point] for point in points]


def _verified_export(directory, kind):
    from .perception import CLASSES, KEYPOINT_NAMES

    directory = Path(directory)
    descriptor = json.loads((directory / "export.json").read_text())
    expected_classes = list(CLASSES) if kind == "segment" else ["fixture"]
    expected_shapes = (
        sorted([[1, 50, 8400], [1, 32, 160, 160]])
        if kind == "segment"
        else [[1, 47, 8400]]
    )
    if (
        descriptor.get("schema") != "modular-perception-onnx-v1"
        or descriptor.get("status") != "PASS"
        or descriptor.get("task") != kind
        or descriptor.get("production_eligible") is not True
        or not descriptor.get("heldout_inference")
        or descriptor.get("class_names") != expected_classes
        or (kind == "pose" and descriptor.get("keypoint_names") != list(KEYPOINT_NAMES))
        or not is_sha256(descriptor.get("snapshot_sha256"))
        or not is_sha256(descriptor.get("source_checkpoint_sha256"))
        or descriptor.get("training_manifest", {}).get("dataset_sha256")
        != descriptor["snapshot_sha256"]
        or descriptor.get("opset") != 17
        or descriptor.get("batch") != 1
        or any(descriptor.get(key) is not False for key in ("half", "dynamic", "nms"))
        or descriptor.get("input", {}).get("shape") != [1, 3, 640, 640]
        or descriptor.get("input", {}).get("dtype") != "float32"
        or sorted(item["shape"] for item in descriptor.get("outputs", ()))
        != expected_shapes
        or any(item.get("dtype") != "tensor(float)" for item in descriptor["outputs"])
    ):
        raise ValueError(f"{kind} export lacks the verified production ONNX contract")
    model = directory / "model.onnx"
    if _sha(model) != descriptor.get("onnx_sha256"):
        raise ValueError(f"{kind} export ONNX digest mismatch")
    return descriptor, model


def _validation_dataset(directory):
    directory = Path(directory)
    certificate = (directory / "production_certificate.json").read_bytes()
    certificate_hash = hashlib.sha256(certificate).hexdigest()
    if (
        certificate_hash
        != (directory / "production_certificate.sha256").read_text().strip()
    ):
        raise ValueError("Validation certificate SHA256 sidecar mismatch")
    decoded = json.loads(certificate)
    count = verify_validation_certificate(decoded)
    snapshot = directory / "snapshot.json"
    snapshot_hash = _sha(snapshot)
    if (
        decoded["snapshot_sha256"] != snapshot_hash
        or snapshot_hash != (directory / "snapshot.sha256").read_text().strip()
        or decoded["counts"] != json.loads(snapshot.read_text())["counts"]
    ):
        raise ValueError("Production validation certificate and snapshot bytes differ")
    return (
        decoded,
        certificate,
        {
            "file": "validation-certificate.json",
            "sha256": certificate_hash,
            "snapshot_sha256": snapshot_hash,
            "heldout_images": count,
        },
    )


def _validation_head(kind, path, export_directory, certificate, descriptor):
    """Verify upstream evidence and retain the exact checkpoint proof and metric bytes."""
    raw = Path(path).read_bytes()
    evidence = json.loads(raw)
    filename = f"{kind}-validation.json"
    proof_name = filename
    proof = raw
    if "immutable_models" in evidence:
        proof_name = f"{kind}-training-proof.json"
        proof = (Path(export_directory) / "wrapper_result.json").read_bytes()
    result = validation_result(
        kind, evidence, json.loads(proof), certificate, descriptor
    )
    result.update(
        receipt_file=filename,
        receipt_sha256=hashlib.sha256(raw).hexdigest(),
        training_proof_file=proof_name,
        training_proof_sha256=hashlib.sha256(proof).hexdigest(),
    )
    return result, {filename: raw, proof_name: proof}


def _indexed_validation(approval_file, heads, exports):
    from .index_quality import SCHEMA, digest, index_result, require_matching_heads

    approval = Path(approval_file).read_bytes()
    authorization = {
        "schema": SCHEMA,
        "file": "source-approval.json",
        "sha256": digest(approval),
    }
    files = {authorization["file"]: approval}
    results = {}
    for kind, directory, candidate_file, run_directory in heads:
        run = Path(run_directory)
        descriptor, _ = exports[kind]
        checkpoint = Path(directory) / "model.pt"
        if _sha(checkpoint) != descriptor["source_checkpoint_sha256"]:
            raise ValueError(f"{kind} trained checkpoint changed after export")
        paths = {
            "candidate": Path(candidate_file),
            "epochs": run / "epoch_metrics.jsonl",
            "index": run / "input-index.json",
            "parents": run / "input-validation_parents.json",
            "launch": run / "launch.json",
            "training": run / "training_manifest.json",
        }
        for rank in range(descriptor["training_manifest"]["world_size"]):
            paths[f"rank{rank}"] = run / f"rank{rank}_training_proof.json"
        contents = {name: path.read_bytes() for name, path in paths.items()}
        candidate = json.loads(contents["candidate"])
        if candidate.get("export") != descriptor:
            raise ValueError(
                f"{kind} candidate does not bind the actual export descriptor"
            )
        result = index_result(
            kind,
            contents,
            approval,
            {
                "sha256": descriptor["onnx_sha256"],
                "snapshot_sha256": descriptor["snapshot_sha256"],
                "source_checkpoint_sha256": descriptor["source_checkpoint_sha256"],
            },
        )
        result["inputs"] = {}
        for name, raw in contents.items():
            filename = f"{kind}-{paths[name].name}"
            result["inputs"][name] = {"file": filename, "sha256": digest(raw)}
            files[filename] = raw
        results[kind] = result
    require_matching_heads(results)
    return authorization, files, results


def export_trained(
    output,
    *,
    segment,
    pose,
    segment_validation,
    pose_validation,
    validation_dataset,
    locked_assets,
    fixture_spec,
    repo=ROOT,
    revision="HEAD",
    allow_mixed=False,
    segment_training_run=None,
    pose_training_run=None,
):
    """Freeze the exact committed entrant and its two production ONNX artifacts."""
    from .perception import CLASSES, KEYPOINT_NAMES

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    exports = {
        "segment": _verified_export(segment, "segment"),
        "pose": _verified_export(pose, "pose"),
    }
    indexed = segment_training_run is not None or pose_training_run is not None
    if indexed:
        if segment_training_run is None or pose_training_run is None:
            raise ValueError("Native proof requires both raw training-run directories")
        heads = (
            ("segment", segment, segment_validation, segment_training_run),
            ("pose", pose, pose_validation, pose_training_run),
        )
        authorization, evidence_files, validation = _indexed_validation(
            validation_dataset, heads, exports
        )
    else:
        certificate, certificate_bytes, authorization = _validation_dataset(
            validation_dataset
        )
        validation = {}
        evidence_files = {authorization["file"]: certificate_bytes}
        for kind, directory, path in (
            ("segment", segment, segment_validation),
            ("pose", pose, pose_validation),
        ):
            validation[kind], payloads = _validation_head(
                kind, path, directory, certificate, exports[kind][0]
            )
            evidence_files.update(payloads)
    snapshots = {
        kind: descriptor["snapshot_sha256"] for kind, (descriptor, _) in exports.items()
    }
    matched = snapshots["segment"] == snapshots["pose"]
    if not matched and not indexed and not allow_mixed:
        raise ValueError(
            "Mixed production exports require a separately labelled candidate"
        )

    commit = _source_revision(repo, revision)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "candidate"
        participant = stage / "participant"
        weights = stage / "weights"
        participant.mkdir(parents=True)
        weights.mkdir()
        _copy_locked_assets(locked_assets, weights)
        _stage_participant(participant, repo, commit, TRAINED_FILES, TRAINED_ENTRY)

        model_manifest = {
            "schema": "modular-perception-onnx-v1",
            "production_eligible": True,
            "snapshot_sha256": snapshots["segment"] if matched else None,
            "snapshot_sha256_by_kind": snapshots,
            "classes": list(CLASSES),
            "keypoint_names": list(KEYPOINT_NAMES),
            "fixture_anchors_m": _anchors(fixture_spec),
            "validation": validation,
            "validation_certificate": authorization,
        }
        for filename, content in evidence_files.items():
            (weights / filename).write_bytes(content)
        training = {}
        for kind, (descriptor, model) in exports.items():
            destination = weights / f"{kind}.onnx"
            shutil.copyfile(model, destination)
            digest = _sha(destination)
            if digest != descriptor["onnx_sha256"]:
                raise ValueError(f"{kind} artifact changed while freezing")
            model_manifest[kind] = {
                "file": destination.name,
                "sha256": digest,
                "source_checkpoint_sha256": descriptor["source_checkpoint_sha256"],
                "snapshot_sha256": snapshots[kind],
            }
            training[kind] = descriptor
        _json(weights / "modular_perception.json", model_manifest)

        receipt = {
            "schema": "modular-trained-candidate-v1",
            "challenger_revision": commit,
            "support_source_revision": LOCKED_MOTION,
            "fixture_spec_sha256": _sha(Path(fixture_spec)),
            "observation_only": True,
            "snapshot_sha256": snapshots["segment"] if matched else None,
            "snapshot_sha256_by_kind": snapshots,
            "candidate_pairing": "matched_certified_image_roster"
            if indexed
            else "matched_production"
            if matched
            else "mixed_production",
            "training": training,
            "validation": validation,
            "validation_certificate": authorization,
            "files": _capsule_files(stage),
        }
        _json(stage / "receipt.json", receipt)
        stage.rename(output)
    return receipt


def export_optical(
    output, *, locked_assets, optical_weights=None, repo=ROOT, revision="HEAD"
):
    """Freeze a separate optical entrant and its explicit geometry assets."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    assets = Path(optical_weights).resolve() if optical_weights is not None else None
    if assets is not None and not assets.is_dir():
        raise ValueError("Optical asset directory was not found")
    asset_paths = sorted(assets.rglob("*")) if assets is not None else ()
    if any(asset.is_symlink() for asset in asset_paths):
        raise ValueError("Optical snapshot assets must be ordinary files")
    commit = _source_revision(repo, revision)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "candidate"
        participant = stage / "participant"
        participant.mkdir(parents=True)
        weights = stage / "weights"
        weights.mkdir()
        _stage_participant(participant, repo, commit, OPTICAL_FILES, OPTICAL_ENTRY)
        for asset in (p for p in asset_paths if p.is_file()):
            destination = weights / asset.relative_to(assets)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset, destination)
        _copy_locked_assets(locked_assets, weights)
        receipt = {
            "schema": "modular-optical-candidate-v1",
            "mode": "optical",
            "observation_only": True,
            "challenger_revision": commit,
            "support_source_revision": LOCKED_MOTION,
            "files": _capsule_files(stage),
        }
        _json(stage / "receipt.json", receipt)
        stage.rename(output)
    return receipt


def export(output, *, repo=ROOT):
    output = Path(output).resolve()
    receipt = output.with_name(output.name + ".manifest.json")
    if output.exists() or receipt.exists():
        raise FileExistsError(output)
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", BASELINE])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "participant"
        stage.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(stage, filter="data")
        package = stage / "modular_scripted"
        package.mkdir()
        for name in PARTICIPANT_FILES:
            shutil.copyfile(Path(__file__).with_name(name), package / name)
        (stage / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "contract": "v0",
                    "entry_point": "modular_scripted.policy:ModularScriptedPolicy",
                }
            )
            + "\n"
        )
        hashes = {
            p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        record = {
            "baseline_revision": BASELINE,
            "challenger_revision": subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip(),
            "participant_sha256": hashes,
            "observation_only": True,
            "weights": "Requires original pinned calibration under /weights; learned perception separately versioned when available",
        }
        stage.rename(output)
    receipt.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--locked-assets",
        type=Path,
        help="pinned numeric calibration for frozen primitive motion",
    )
    p.add_argument(
        "--optical", action="store_true", help="explicit optical provider mode"
    )
    p.add_argument(
        "--optical-weights", type=Path, help="explicit optical provider asset directory"
    )
    p.add_argument(
        "--segment", type=Path, help="verified production segment export directory"
    )
    p.add_argument(
        "--pose", type=Path, help="verified production pose export directory"
    )
    p.add_argument("--fixture-spec", type=Path, help="participant pack fixture_v3.json")
    p.add_argument(
        "--segment-validation",
        type=Path,
        help="exact segmentation epoch wrapper or validation report",
    )
    p.add_argument(
        "--pose-validation",
        type=Path,
        help="exact pose epoch wrapper or validation report",
    )
    p.add_argument(
        "--validation-dataset",
        type=Path,
        help="pinned production snapshot and certificate metadata",
    )
    p.add_argument(
        "--segment-training-run",
        type=Path,
        help="original segment training-run receipts for a certified image index",
    )
    p.add_argument(
        "--pose-training-run",
        type=Path,
        help="original pose training-run receipts for a certified image index",
    )
    p.add_argument("--revision", default="HEAD", help="exact entrant source commit")
    p.add_argument(
        "--allow-mixed-production",
        action="store_true",
        help="label a separate mixed-snapshot candidate",
    )
    a = p.parse_args()
    trained_inputs = (
        a.segment,
        a.pose,
        a.fixture_spec,
        a.segment_validation,
        a.pose_validation,
        a.validation_dataset,
    )
    if a.optical or a.optical_weights:
        if (
            any(trained_inputs)
            or a.allow_mixed_production
            or a.segment_training_run
            or a.pose_training_run
        ):
            p.error("choose one optical or trained mode for each immutable export")
        if not a.locked_assets:
            p.error("optical mode requires pinned primitive --locked-assets")
        result = export_optical(
            a.output,
            optical_weights=a.optical_weights,
            locked_assets=a.locked_assets,
            revision=a.revision,
        )
        print(json.dumps({"output": str(a.output), "files": len(result["files"])}))
        return
    if any(trained_inputs) or a.segment_training_run or a.pose_training_run:
        if not all(trained_inputs) or not a.locked_assets:
            p.error(
                "trained export requires both heads, their validation evidence, production dataset metadata, and fixture spec"
            )
        result = export_trained(
            a.output,
            segment=a.segment,
            pose=a.pose,
            segment_validation=a.segment_validation,
            pose_validation=a.pose_validation,
            validation_dataset=a.validation_dataset,
            locked_assets=a.locked_assets,
            fixture_spec=a.fixture_spec,
            revision=a.revision,
            allow_mixed=a.allow_mixed_production,
            segment_training_run=a.segment_training_run,
            pose_training_run=a.pose_training_run,
        )
        print(json.dumps({"output": str(a.output), "files": len(result["files"])}))
        return
    result = export(a.output)
    print(
        json.dumps(
            {"output": str(a.output), "files": len(result["participant_sha256"])}
        )
    )


if __name__ == "__main__":
    main()
