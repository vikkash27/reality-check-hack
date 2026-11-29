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

BASELINE = "c11228afb56e525935cc41873a57bb8172a947c1"
ROOT = Path(__file__).resolve().parents[3]
PARTICIPANT_FILES = (
    "__init__.py",
    "policy.py",
    "safety.py",
    "reacquire.py",
    "perception.py",
    "servo.py",
)
TRAINED_FILES = (
    "__init__.py",
    "generic_policy.py",
    "generic_skills.py",
    "goal_assignment.py",
    "perception.py",
    "safety.py",
    "servo.py",
)
TRAINED_ENTRY = "modular_scripted.generic_policy:TrainedGenericPolicy"


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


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
        or not _digest(descriptor.get("snapshot_sha256"))
        or not _digest(descriptor.get("source_checkpoint_sha256"))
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


def export_trained(
    output,
    *,
    segment,
    pose,
    fixture_spec,
    repo=ROOT,
    revision="HEAD",
    allow_mixed=False,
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
    snapshots = {
        kind: descriptor["snapshot_sha256"] for kind, (descriptor, _) in exports.items()
    }
    matched = snapshots["segment"] == snapshots["pose"]
    if not matched and not allow_mixed:
        raise ValueError(
            "Mixed production exports require a separately labelled candidate"
        )

    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"],
        text=True,
    ).strip()
    support = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            BASELINE,
            "kinematics.py",
            "ATTRIBUTION.md",
            "scripts",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "candidate"
        participant = stage / "participant"
        weights = stage / "weights"
        participant.mkdir(parents=True)
        weights.mkdir()
        with tarfile.open(fileobj=io.BytesIO(support)) as archive:
            archive.extractall(participant, filter="data")

        package = participant / "modular_scripted"
        package.mkdir()
        for name in TRAINED_FILES:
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
                "entry_point": TRAINED_ENTRY,
            },
        )

        model_manifest = {
            "schema": "modular-perception-onnx-v1",
            "production_eligible": True,
            "snapshot_sha256": snapshots["segment"] if matched else None,
            "snapshot_sha256_by_kind": snapshots,
            "classes": list(CLASSES),
            "keypoint_names": list(KEYPOINT_NAMES),
            "fixture_anchors_m": _anchors(fixture_spec),
        }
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
            }
            training[kind] = descriptor
        _json(weights / "modular_perception.json", model_manifest)

        receipt = {
            "schema": "modular-trained-candidate-v1",
            "challenger_revision": commit,
            "support_source_revision": BASELINE,
            "fixture_spec_sha256": _sha(Path(fixture_spec)),
            "observation_only": True,
            "snapshot_sha256": snapshots["segment"] if matched else None,
            "snapshot_sha256_by_kind": snapshots,
            "candidate_pairing": "matched_production"
            if matched
            else "mixed_production",
            "training": training,
            "files": {
                path.relative_to(stage).as_posix(): _sha(path)
                for path in sorted(stage.rglob("*"))
                if path.is_file()
            },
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
        "--segment", type=Path, help="verified production segment export directory"
    )
    p.add_argument(
        "--pose", type=Path, help="verified production pose export directory"
    )
    p.add_argument("--fixture-spec", type=Path, help="participant pack fixture_v3.json")
    p.add_argument(
        "--revision", default="HEAD", help="exact trained entrant source commit"
    )
    p.add_argument(
        "--allow-mixed-production",
        action="store_true",
        help="label a separate mixed-snapshot candidate",
    )
    a = p.parse_args()
    if a.segment or a.pose or a.fixture_spec:
        if not all((a.segment, a.pose, a.fixture_spec)):
            p.error("trained export requires --segment, --pose and --fixture-spec")
        result = export_trained(
            a.output,
            segment=a.segment,
            pose=a.pose,
            fixture_spec=a.fixture_spec,
            revision=a.revision,
            allow_mixed=a.allow_mixed_production,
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
