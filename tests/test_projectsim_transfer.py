import json
from pathlib import Path
import unittest

from data_pipeline.projectsim_transfer.assets import ASSETS,REV

EVIDENCE=Path(__file__).resolve().parents[1]/"data_pipeline/projectsim_transfer/evidence"


def load(name):
    return json.loads((EVIDENCE/name).read_text())


class ProjectSimTransferTests(unittest.TestCase):
    def test_source_scale_and_size(self):
        assets=load("assets.json")
        self.assertEqual(assets["revision"],REV)
        self.assertEqual(set(ASSETS),{v["key"] for v in assets["parts"]})
        for a in assets["parts"]:
            side=a["sidecar"]
            lo,hi=a["bounds_source_m"]
            self.assertAlmostEqual(a["unit_scale_m"],1)
            self.assertAlmostEqual(1000*(hi[2]-lo[2]),side["part"]["height_mm"],delta=.002)
            self.assertAlmostEqual(side["mass_kg"],side["volume_m3"]*side["density_kg_m3"],places=8)
            self.assertGreater(a["triangles"],1000)

    def test_washer_pair_is_render_only_and_diagonals_reproduce(self):
        rows=load("washer_ablation.json")["runs"]
        self.assertEqual(len(rows),8)
        self.assertEqual(sum(r["exactly_reproduces_original"] is True for r in rows),4)
        for seed in (93001,93003):
            for geometry in ("participant","projectsim"):
                pair={r["appearance"]:r for r in rows if (r["geometry"],r["seed"])==(geometry,seed)}
                grey,brass=pair["grey"],pair["brass"]
                for k in ("initial_state_hash","mass_kg","sliding_friction","start_xyz_m","instruction"):
                    self.assertEqual(grey[k],brass[k])
                self.assertNotEqual(grey["rgba"],brass["rgba"])
                self.assertEqual(brass["motion"]["pad_contact_steps"],0)
                self.assertGreater(grey["motion"]["max_lift_with_pad_m"],.18)
                self.assertEqual(grey["success"],geometry=="projectsim")

    def test_mixed_matches_all_current_observations(self):
        mixed,solo=load("mixed.json"),load("solo.json")
        self.assertTrue(all(mixed["matching_reset"].values()))
        self.assertTrue(all(mixed["goals_differ"].values()))
        for a,b in zip(mixed["runs"],solo["runs"]):
            self.assertEqual(a["target"],b["target"])
            self.assertEqual(a["start_xyz_m"],b["start_xyz_m"])
            self.assertIsNone(b["decoy"])
            self.assertFalse(a["success"] or b["success"])


if __name__=="__main__":
    unittest.main()
