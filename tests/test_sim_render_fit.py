import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "training/sim_render_fit/evidence/v1"
EXTRAS = all(importlib.util.find_spec(m) for m in ("numpy", "torch", "scipy", "PIL"))


class FrozenSimRenderFitTests(unittest.TestCase):
    def test_folds_and_budget(self):
        manifest = json.loads((EVIDENCE / "manifest.json").read_text())
        rows = manifest["parents"]
        self.assertEqual(len({r["parent"] for r in rows}), len(rows))
        self.assertEqual(len({r["seed"] for r in rows}), len(rows))
        train = [r for r in rows if r["fold"] == "train"]
        test = [r for r in rows if r["fold"] == "test"]
        self.assertEqual((len(train), len(test)), (36, 28))
        self.assertEqual({r["catalog_split"] for r in train}, {"development"})
        self.assertFalse(any(r["catalog_split"] == "final" for r in rows))
        paired = [r for r in train if set(r["views"]) == {"native", "warm", "cool"}]
        self.assertEqual(len(paired), 6)
        self.assertTrue(all(set(r["views"]) == {"native"} for r in test))
        train_shapes = {r["shape"] for r in train if r["source"] == "team"}
        test_shapes = {r["shape"] for r in test if r["source"] == "team"}
        self.assertEqual(test_shapes, {"peg", "sphere"})
        self.assertFalse(train_shapes & test_shapes)
        fits = json.loads((EVIDENCE / "training.json").read_text())["models"]
        for key in ("sampled_pixels", "updates", "positive_pixels"):
            self.assertEqual(fits["mixed"][key], fits["native"][key])
        mixed = fits["mixed"]["source_pixels"]
        self.assertEqual(mixed["warm"], mixed["cool"])
        self.assertGreater(mixed["warm"], 0)

    def test_frozen_metrics_digests_and_counts(self):
        results = json.loads((EVIDENCE / "metrics.json").read_text())
        rows = json.loads((EVIDENCE / "frames.json").read_text())
        for field, file in (
            ("manifest_sha256", "manifest.json"),
            ("results_sha256", "frames.json"),
        ):
            self.assertEqual(
                results[field],
                hashlib.sha256((EVIDENCE / file).read_bytes()).hexdigest(),
            )
        for arm, groups in results["models"].items():
            selected = [r for r in rows if r["model"] == arm]
            self.assertEqual(len(selected), 84)
            for role in ("left", "right", "wrist"):
                views = [r for r in selected if r["role"] == role]
                self.assertEqual(len(views), 28)
                self.assertEqual(
                    sum(r["matched"] for r in views), groups[role]["matched"]
                )
                self.assertEqual(
                    sum(len(r["targets"]) for r in views), groups[role]["targets"]
                )


@unittest.skipUnless(EXTRAS, "requires perception experiment dependencies")
class PerceptionTests(unittest.TestCase):
    def test_features_are_identical_for_sparse_and_dense_inference(self):
        import numpy as np

        from training.sim_render_fit.model import features

        rgb = np.random.default_rng(17).integers(0, 256, (28, 51, 3), dtype=np.uint8)
        locations = [0, 112, 342, 1417]
        np.testing.assert_array_equal(
            features(rgb)[locations], features(rgb, locations)
        )

    def test_one_blob_cannot_claim_two_targets(self):
        import numpy as np

        from training.sim_render_fit.score import measure

        target = np.zeros((16, 16), np.uint8)
        target[2:6, 3:8] = 6
        target[6:10, 3:8] = 7
        result = measure(target > 0, target)
        self.assertEqual(
            (len(result["targets"]), result["proposals"], result["matched"]), (2, 1, 1)
        )

    def test_off_camera_frames_still_count_false_positives(self):
        import numpy as np

        from training.sim_render_fit.score import measure, summary

        target = np.zeros((16, 16), np.uint8)
        predicted = np.zeros_like(target, dtype=bool)
        predicted[2:6, 2:6] = True
        result = summary([measure(predicted, target)])
        self.assertEqual(result["false_positives"], 1)
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["centroid_median_px"])


if __name__ == "__main__":
    unittest.main()
