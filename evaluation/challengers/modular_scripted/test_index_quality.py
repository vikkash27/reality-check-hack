"""Stale validation values can appear on ordinary training-only epochs."""

import json
import unittest

from .index_quality import validated_epoch


class EffectiveEpochTest(unittest.TestCase):
    def test_reject_stale_or_unbound_epoch_rows(self):
        sha = "a" * 64
        row = {
            "epoch": 2,
            "checkpoint_sha256": sha,
            "validation_ran": True,
            "validation_epoch": 2,
            "nonfinite_metrics": {},
            "metrics": {"metrics/mAP50(M)": 0.76},
        }

        def checked(measured, saved, epoch=2):
            return validated_epoch(
                "segment",
                {"epoch": epoch, "checkpoint_sha256": sha, "measured_epoch": measured},
                json.dumps(saved).encode(),
            )

        self.assertEqual(checked(row, row), ("metrics/mAP50(M)", 0.76))
        for update in (
            {"epoch": 3},
            {"validation_ran": False},
            {"validation_epoch": 1},
            {"checkpoint_sha256": "b" * 64},
            {"metrics": {"metrics/mAP50(M)": 0.70}},
        ):
            changed = {**row, **update}
            with self.subTest(update=update), self.assertRaises(ValueError):
                checked(changed, changed, changed["epoch"])
        with self.assertRaises(ValueError):
            checked(row, {**row, "metrics": {"metrics/mAP50(M)": 0.78}})
