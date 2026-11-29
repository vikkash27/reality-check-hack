"""Regression checks for exact production model quality admission."""

import unittest
from copy import deepcopy

from .quality import PACK_REVISION, validation_result

DATA = "a" * 64
TRAIN = "b" * 64
CHECKPOINT = "c" * 64
CERT = {
    "schema": "modular-production-certificate-v1",
    "status": "CERTIFIED",
    "participant_revision": PACK_REVISION,
    "snapshot_sha256": DATA,
    "approval_sha256": "d" * 64,
    "counts": {"train": 6486, "val": 3564},
}


def wrapper(kind, metric, score, *, dataset=DATA):
    return {
        "status": "PASS",
        "kind": kind,
        "smoke": False,
        "pilot_smoke_only": False,
        "rank_proofs": [
            {
                "backward_observed": True,
                "optimizer_updates": 1,
                "parameter_delta_abs_max": 0.001,
            }
        ],
        "snapshot_sha256": dataset,
        "metrics": {
            "checkpoint_sha256": CHECKPOINT,
            "dataset_sha256": dataset,
            "nonfinite_metrics": {},
            "metrics": {metric: score},
        },
    }


class ProductionQuality(unittest.TestCase):
    def test_strict_threshold_for_both_heads(self):
        model = {"source_checkpoint_sha256": CHECKPOINT, "snapshot_sha256": DATA}
        for kind, metric, threshold in (
            ("segment", "metrics/mAP50(M)", 0.70),
            ("pose", "metrics/mAP50(P)", 0.60),
        ):
            for score in (threshold - 0.001, threshold, float("nan"), 1.1):
                with self.subTest(kind=kind, score=score):
                    result = wrapper(kind, metric, score)
                    with self.assertRaisesRegex(ValueError, "requires"):
                        validation_result(kind, result, result, CERT, model)
            result = wrapper(kind, metric, threshold + 0.001)
            proof = validation_result(kind, result, result, CERT, model)
            self.assertEqual(proof["metrics"][metric], threshold + 0.001)
            self.assertEqual(proof["certified_heldout_images"], 3564)

    def test_epoch_must_match_exact_checkpoint_and_real_training(self):
        model = {"source_checkpoint_sha256": CHECKPOINT, "snapshot_sha256": DATA}
        result = wrapper("segment", "metrics/mAP50(M)", 0.89)
        mismatch = deepcopy(result)
        mismatch["metrics"]["checkpoint_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "checkpoint and held-out"):
            validation_result("segment", mismatch, mismatch, CERT, model)
        smoke = dict(result, smoke=True)
        with self.assertRaisesRegex(ValueError, "non-smoke"):
            validation_result("segment", smoke, smoke, CERT, model)
        pilot = dict(result, pilot_smoke_only=True)
        with self.assertRaisesRegex(ValueError, "non-smoke"):
            validation_result("segment", pilot, pilot, CERT, model)

    def test_independent_validation_pins_both_snapshots_and_true_pose_map(self):
        model = {"source_checkpoint_sha256": CHECKPOINT, "snapshot_sha256": TRAIN}
        training = wrapper("pose", "metrics/mAP50(P)", 0.58, dataset=TRAIN)
        report = {
            "immutable_models": {"pose": CHECKPOINT},
            "snapshot_sha256": DATA,
            "counts": CERT["counts"],
            "raw_pose_metrics": {"metrics/mAP50(P)": 0.61},
        }
        proof = validation_result("pose", report, training, CERT, model)
        self.assertEqual(proof["training_snapshot_sha256"], TRAIN)
        self.assertEqual(proof["validation_snapshot_sha256"], DATA)
        report["raw_pose_metrics"] = {"metrics/mAP50(B)": 0.99, "PCK@5": 0.99}
        with self.assertRaisesRegex(ValueError, "requires"):
            validation_result("pose", report, training, CERT, model)
        report["counts"] = {"train": 6486, "val": 3563}
        with self.assertRaisesRegex(ValueError, "held-out split"):
            validation_result("pose", report, training, CERT, model)


if __name__ == "__main__":
    unittest.main()
