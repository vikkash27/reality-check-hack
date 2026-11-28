import json
import tempfile
import unittest
from pathlib import Path

from data_pipeline.expanded_native.cloud import validate_plan


class CollectionLeaseTests(unittest.TestCase):
    def parse(self, jobs):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plan.json"
            path.write_text(json.dumps(jobs))
            return validate_plan(path)

    def test_new_families_can_share_a_wave_with_disjoint_scene_leases(self):
        jobs = self.parse([
            {"family": "thin_washer", "seeds": [21860700]},
            {"family": "leaning_bolt", "seeds": [21860800]},
            {"family": "ordered", "seeds": [21860900]},
        ])
        self.assertEqual(len(jobs), 3)

    def test_cross_family_seed_reuse_is_rejected_before_launch(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.parse([
                {"family": "thin_washer", "seeds": [21860700]},
                {"family": "ordered", "seeds": [21860700]},
            ])


if __name__ == "__main__":
    unittest.main()
