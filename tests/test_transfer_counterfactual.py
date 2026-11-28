import copy
import json
import os
from pathlib import Path
import unittest

from data_pipeline.transfer_counterfactual.verify import verify_reset_pair, verify

EVIDENCE = Path(__file__).resolve().parents[1] / "data_pipeline/transfer_counterfactual/evidence.json"


class TransferCounterfactualTest(unittest.TestCase):
    def setUp(self):
        self.branches = json.loads(EVIDENCE.read_text())["source"]["attempts"][0]

    def test_recorded_physical_siblings(self):
        verify_reset_pair(*self.branches)

    def test_reject_counterfeit_siblings(self):
        for key, value in [
            (("reset", "physics"), "other"),
            (("reset", "current", "wrist"), "other"),
            (("reset", "proprio"), "other"),
            (("reset", "goal", "right"), self.branches[0]["reset"]["goal"]["right"]),
            (("reset", "instruction"), self.branches[0]["reset"]["instruction"]),
            (("catalog_split",), "final"),
            (("scene_group",), "different-parent"),
            (("physical", "world_score", "hold_steps"), 5),
            (("physical", "world_score", "decoys_clear"), False),
            (("physical", "released"), False),
            (("replayed",), False),
            (("other_xy_error_m",), 0),
        ]:
            with self.subTest(key=key):
                right = copy.deepcopy(self.branches[1])
                field = right
                for part in key[:-1]:
                    field = field[part]
                field[key[-1]] = value
                with self.assertRaises(ValueError):
                    verify_reset_pair(self.branches[0], right)

    @unittest.skipUnless(os.environ.get("RC_COUNTERFACTUAL_DATA"), "needs local data artifact")
    def test_saved_windows_against_native_journals(self):
        observed = verify(Path(os.environ["RC_COUNTERFACTUAL_DATA"]))
        self.assertEqual(observed, json.loads(EVIDENCE.read_text())["target_contrasts"])


if __name__ == "__main__":
    unittest.main()
