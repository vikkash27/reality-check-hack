"""Semantic compatibility checks for real 18-landmark support-pose exports."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .perception import (
    CLASSES,
    KEYPOINT_NAMES,
    SUPPORT_KEYPOINT_NAMES,
    SUPPORT_POSE_CLASSES,
    SUPPORT_VISIBLE_SLOTS,
    Perception,
    decode_pose,
    decode_pose_instances,
    pose_layout,
)


def contract():
    return {
        "schema": "compact-physical-pose-model-data-v1",
        "class_names": list(SUPPORT_POSE_CLASSES),
        "keypoint_names": list(SUPPORT_KEYPOINT_NAMES),
        "kpt_shape": [18, 3],
        "expected_raw_prediction_channels": 62,
        "visible_slots_by_class": {
            k: list(v) for k, v in SUPPORT_VISIBLE_SLOTS.items()
        },
    }


def prediction():
    rows = np.zeros((1, 62, 4), np.float32)
    for i in range(4):
        rows[0, :4, i] = [100 + 110 * i, 300, 60, 60]
        rows[0, 4 + i, i] = 0.8 + 0.04 * i
        rows[0, 8:, i] = np.array([[20 + j, 160 + j, 0.9] for j in range(18)]).ravel()
    return rows


class ExpandedPoseContract(unittest.TestCase):
    def test_explicit_semantic_host_slots_and_fixture_selection(self):
        rows = decode_pose_instances([prediction()], contract=contract())
        self.assertEqual(rows[0]["class_name"], "washer_support")
        by_class = {row["class_name"]: row for row in rows}
        for name, slots in SUPPORT_VISIBLE_SLOTS.items():
            self.assertEqual(
                set(by_class[name]["landmarks"]),
                {SUPPORT_KEYPOINT_NAMES[i] for i in slots},
            )
        np.testing.assert_allclose(
            by_class["bolt_post"]["landmarks"]["bolt_tip"], [34, 34, 0.9]
        )
        fixture = decode_pose([prediction()], contract=contract())
        self.assertEqual(fixture.shape, (14, 3))
        np.testing.assert_allclose(fixture[0], [20, 20, 0.9])

    def test_support_never_substitutes_for_missing_fixture(self):
        p = prediction()
        p[0, 4, :] = 0
        self.assertIsNone(decode_pose([p], contract=contract()))

    def test_contract_is_required_and_order_is_not_inferred(self):
        with self.assertRaises(ValueError):
            decode_pose([prediction()])
        for key in ("class_names", "keypoint_names"):
            bad = contract()
            bad[key].reverse()
            with self.assertRaises(ValueError):
                pose_layout(bad)
        bad = contract()
        bad["visible_slots_by_class"]["bolt_post"] = [0, 1]
        with self.assertRaises(ValueError):
            pose_layout(bad)

    def test_nonfinite_wrong_width_and_off_frame(self):
        for p in (np.zeros((1, 61, 1)), np.full((1, 62, 1), np.nan)):
            with self.assertRaises(ValueError):
                decode_pose([p], contract=contract())
        p = prediction()
        p[0, 8 + 14 * 3 + 1, 1] = 100
        rows = decode_pose_instances([p], contract=contract())
        bolt = next(r for r in rows if r["class_name"] == "bolt_post")
        self.assertEqual(bolt["landmarks"]["bolt_tip"][2], 0)

    def test_real_pose_session_output_reaches_fixture_geometry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            data = contract()
            (root / "contract.json").write_text(json.dumps(data))
            manifest = {
                "schema": "modular-perception-onnx-v1",
                "classes": list(CLASSES),
                "keypoint_names": list(KEYPOINT_NAMES),
                "fixture_anchors_m": np.zeros((14, 3)).tolist(),
                "pose_data_contract": {
                    "file": "contract.json",
                    "sha256": hashlib.sha256(
                        (root / "contract.json").read_bytes()
                    ).hexdigest(),
                },
            }
            for kind in ("segment", "pose"):
                (root / kind).write_bytes(kind.encode())
                manifest[kind] = {
                    "file": kind,
                    "sha256": hashlib.sha256(kind.encode()).hexdigest(),
                }
            (root / "modular_perception.json").write_text(json.dumps(manifest))

            class Session:
                def __init__(self, path):
                    self.kind = path.name

                def get_inputs(self):
                    return [SimpleNamespace(name="images")]

                def run(self, names, feed):
                    return (
                        [prediction()]
                        if self.kind == "pose"
                        else [np.zeros((1, 50, 1)), np.zeros((1, 32, 160, 160))]
                    )

            perception = Perception(root, session_factory=Session)
            with patch(
                "evaluation.challengers.modular_scripted.perception.register_fixture",
                return_value={"from_e36": True},
            ) as registration:
                result = perception.predict(np.zeros((360, 640, 3), np.uint8), "left")
            np.testing.assert_allclose(registration.call_args.args[0][0], [20, 20, 0.9])
            self.assertEqual(result["camera_from_fixture"], {"from_e36": True})
            self.assertEqual(len(result["support_keypoints"]), 3)
            (root / "contract.json").write_text("{}")
            with self.assertRaises(ValueError):
                Perception(root, session_factory=Session)


class PerHeadCertificates(unittest.TestCase):
    def test_separate_splits_verified_and_cross_head_reuse_rejected(self):
        from .quality import PACK_REVISION, validation_result, verify_weight_validation
        from .test_quality import CHECKPOINT, wrapper

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            manifest = {"validation": {}, "validation_certificates": {}}

            def write(name, content):
                raw = json.dumps(content).encode()
                (root / name).write_bytes(raw)
                return {"file": name, "sha256": hashlib.sha256(raw).hexdigest()}

            for i, kind in enumerate(("segment", "pose")):
                snapshot = str(i + 1) * 64
                certificate = {
                    "schema": "modular-production-certificate-v1",
                    "status": "CERTIFIED",
                    "participant_revision": PACK_REVISION,
                    "snapshot_sha256": snapshot,
                    "approval_sha256": "a" * 64,
                    "counts": {"train": 3600, "val": 1200 + i},
                }
                authorization = write(kind + "-certificate.json", certificate)
                authorization.update(snapshot_sha256=snapshot, heldout_images=1200 + i)
                manifest["validation_certificates"][kind] = authorization
                metric = "metrics/mAP50(M)" if kind == "segment" else "metrics/mAP50(P)"
                proof = wrapper(kind, metric, 0.8, dataset=snapshot)
                model = {
                    "source_checkpoint_sha256": CHECKPOINT,
                    "snapshot_sha256": snapshot,
                    "sha256": "f" * 64,
                }
                evidence = {
                    "immutable_models": {kind: CHECKPOINT},
                    "immutable_onnx_models": {kind: model["sha256"]},
                    "snapshot_sha256": snapshot,
                    "counts": certificate["counts"],
                    "raw_mask_metrics" if kind == "segment" else "raw_pose_metrics": {
                        metric: 0.8
                    },
                }
                record = validation_result(kind, evidence, proof, certificate, model)
                receipt_pin = write(kind + "-validation.json", evidence)
                proof_pin = write(kind + "-proof.json", proof)
                record.update(
                    receipt_file=receipt_pin["file"],
                    receipt_sha256=receipt_pin["sha256"],
                    training_proof_file=proof_pin["file"],
                    training_proof_sha256=proof_pin["sha256"],
                )
                manifest[kind] = model
                manifest["validation"][kind] = record
            manifest["validation_certificate"] = manifest["validation_certificates"][
                "segment"
            ]
            verify_weight_validation(root, manifest)
            manifest["validation_certificates"]["pose"] = manifest[
                "validation_certificates"
            ]["segment"]
            with self.assertRaises(ValueError):
                verify_weight_validation(root, manifest)

    def test_report_cannot_claim_a_different_onnx_graph(self):
        from .quality import validation_result
        from .test_quality import CERT, CHECKPOINT, DATA, wrapper

        model = {
            "source_checkpoint_sha256": CHECKPOINT,
            "snapshot_sha256": DATA,
            "onnx_sha256": "f" * 64,
        }
        proof = wrapper("pose", "metrics/mAP50(P)", 0.8)
        evidence = {
            "immutable_models": {"pose": CHECKPOINT},
            "immutable_onnx_models": {"pose": "e" * 64},
            "snapshot_sha256": DATA,
            "counts": CERT["counts"],
            "raw_pose_metrics": {"metrics/mAP50(P)": 0.8},
        }
        with self.assertRaises(ValueError):
            validation_result("pose", evidence, proof, CERT, model)


if __name__ == "__main__":
    unittest.main()
