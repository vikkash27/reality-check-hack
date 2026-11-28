"""Cheap offline checks for the transfer-only DEX-17 artifacts."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "data_pipeline/projectsim_curriculum"


def read(name):
    return json.loads((ROOT / name).read_text())


class CurriculumTest(unittest.TestCase):
    def test_catalog_lineage_and_geometry(self):
        catalog = read("assets-v1.json")
        self.assertEqual(catalog["origin"], "local_catalog_derivative")
        self.assertIn("CC BY 4.0", catalog["attribution"])
        assets = catalog["assets"]
        self.assertEqual(len({a["sha256"] for a in assets}), 4)
        self.assertEqual({s["package"] for s in catalog["sources"].values()}, {a["source"] for a in assets})
        for a in assets:
            dims = a["dimensions"]
            lo, hi = a["bounds_m"]
            self.assertAlmostEqual(1000 * (hi[2] - lo[2]), dims["thickness_mm"])
            self.assertGreater(a["triangles"], 1000)
            if a["kind"] == "washer":
                self.assertAlmostEqual(dims["radial_rim_mm"], (dims["outside_mm"] - dims["bore_mm"]) / 2)
                self.assertLess(dims["thickness_mm"], 4)
            else:
                self.assertAlmostEqual(1000 * (hi[0] - lo[0]), dims["across_flats_mm"])
                self.assertGreater(dims["chamfer_depth_mm"], .5)

    def test_physics_probes_use_the_released_meshes(self):
        probe = read("contact-v1.json")
        self.assertFalse(probe["training_eligible"])
        self.assertEqual(probe["stock_demo_count"], 0)
        self.assertEqual(probe["assets_sha256"], hashlib.sha256((ROOT / "assets-v1.json").read_bytes()).hexdigest())
        rows = probe["rows"]
        for asset in read("assets-v1.json")["assets"]:
            pair = [r for r in rows if r["asset"] == asset["id"]]
            self.assertEqual(len(pair), 2)
            self.assertNotEqual(pair[0]["stimulus"], pair[1]["stimulus"])
            if asset["kind"] == "washer":
                self.assertTrue(all(r["native_pose_ok"] for r in pair))
                self.assertGreater(pair[0]["drift_xy_mm"], pair[1]["drift_xy_mm"])
            else:
                self.assertTrue(all(r["drift_xy_mm"] > 1 for r in pair))

    def test_panel_balance_native_contacts_and_replay(self):
        report = read("panel-v1.json")
        replay = read("replay-v1.json")
        self.assertEqual(report["split"], "transfer_only_heldout")
        self.assertFalse(report["training_eligible"])
        self.assertEqual(report["stock_demo_count"], 0)
        self.assertEqual(replay["panel_manifest_sha256"],
                         hashlib.sha256((ROOT / "panel-v1.json").read_bytes()).hexdigest())
        self.assertEqual(len(report["rows"]), 8)
        self.assertEqual(len({(r["asset"], r["seed"]) for r in report["rows"]}), 8)
        self.assertEqual(len(replay["rows"]), 8)
        for r, v in zip(report["rows"], replay["rows"]):
            for key in ("asset", "seed", "steps", "success", "score"):
                self.assertEqual(r[key], v[key])
            self.assertEqual(v["verified_observations"], r["calls"])
            kind = r["block"]
            target = r["start"][kind]
            self.assertEqual(target["xyz_m"][0] > r["start"]["decoy"]["xyz_m"][0],
                             r["seed"] % 2 == 0)
            self.assertTrue(r["decoys_clear"])
            if kind == "washer":
                self.assertEqual(r["collider_count"], 16)
                self.assertGreater(r["pinch_lift_mm"]["washer"], 170)
            else:
                self.assertLess(abs(target["axis_z"][2]), .2)
                self.assertEqual(r["collider_count"], 1)

    def test_remote_preview_has_no_credential_and_reserves_six(self):
        request = read("remote_request.json")
        self.assertEqual(request["url"], "https://api.projectsim.ai/v1/assets/standard")
        self.assertEqual(set(request["headers"]), {"Content-Type", "Idempotency-Key"})
        physics = request["body"]["params"]["physics"]
        self.assertFalse(physics["articulated"])
        self.assertIsNone(physics["collision_granularity"])
        self.assertEqual((request["credits_reserved"], request["credits_settled_on_reconstruction"]), (6, 4))


if __name__ == "__main__":
    unittest.main()
