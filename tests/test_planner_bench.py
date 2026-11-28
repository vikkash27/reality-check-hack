import copy
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import planner_bench as bench


class PlannerBenchTests(unittest.TestCase):
    def setUp(self):
        self.packet = bench.get_packet()
        self.response = bench.reference_submission(self.packet)
        self.response.update(model="unit-test", revision="fixture")
        for row in self.response["predictions"]:
            del row["latency_ms"]

    def test_public_pool_and_answer_free_export(self):
        manifest = bench.loads(bench.MANIFEST.read_text())
        rules = (bench.MANIFEST.parents[1] / "docs/competition/contestants/RULES.md").read_text()
        pool = rules.split("## Public instruction pools")[1]
        expected = [line[2:] for line in pool.splitlines() if line.startswith("- ")]
        actual = [r["instruction"] for r in manifest["cases"] if r["group"].startswith("public_")]
        self.assertCountEqual(actual, expected)
        self.assertEqual(len(expected), 25)
        ids = set()
        for case in self.packet["cases"]:
            self.assertFalse(set(case) - {"case_id", "instruction", "scene_description"})
            self.assertRegex(case["case_id"], "^[0-9a-f]{12}$")
            ids.add(case["case_id"])
        self.assertEqual(len(ids), 31)
        changed = copy.deepcopy(manifest)
        changed["cases"][0]["accepted_skills"] = [["nut_to_pocket"]]
        self.assertEqual(bench.blind_packet(changed), self.packet)
        changed["cases"][0]["instruction"] += " edited"
        self.assertNotEqual(bench.blind_packet(changed)["suite_sha256"], self.packet["suite_sha256"])

    def test_case_id_pairing_and_ordered_language(self):
        for row in self.response["predictions"]:
            if len(row["plan"]["skills"]) == 2:
                row["plan"]["skills"].reverse()
        self.response["predictions"].reverse()
        report = bench.compare([self.response])
        planner = report["planners"][1]
        fixture = [r for r in planner["rows"] if r["group"] == "public_fixture"]
        self.assertEqual(len(fixture), 9)
        self.assertEqual(sum(", then " in r["instruction"] for r in fixture), 4)
        for row in fixture:
            self.assertEqual(row["correct"], ", then " not in row["instruction"])
        self.assertEqual(planner["groups"]["public_fixture"]["correct"], 5)
        self.assertEqual(planner["groups"]["team_scene_text"]["correct"], 0)
        self.assertEqual(planner["summary"]["correct_abstentions"], 4)
        self.assertEqual(planner["summary"]["answered"], 25)
        self.assertEqual(planner["summary"]["correct"], 25)
        self.assertIsNone(planner["summary"]["latency_p95_ms"])
        json.dumps(report, allow_nan=False)

    def test_latency_partial_and_correctness_independent(self):
        rows = self.response["predictions"]
        rows[0]["latency_ms"] = 12
        rows[1]["latency_ms"] = 20
        for row in rows:
            row["plan"]["skills"] = []
        metrics = bench.compare([self.response])["planners"][1]["summary"]
        self.assertEqual((metrics["answered"], metrics["correct"], metrics["latency_samples"]), (0, 4, 2))
        self.assertEqual((metrics["latency_p50_ms"], metrics["latency_p95_ms"]), (16, 20))

    def test_reject_bad_rows_duplicate_missing_and_mixed_packets(self):
        r = self.response
        for patch in [
            {"suite_sha256": "other-hash"}, {"predictions": r["predictions"][:-1]},
            {"predictions": r["predictions"] + r["predictions"][:1]},
            {"expected": []}, {"model": ""}, {"revision": None},
        ]:
            with self.subTest(patch=list(patch)), self.assertRaises(ValueError):
                bench.compare([{**r, **patch}])
        for patch in [
            {"case_id": "other"}, {"case_id": []}, {"group": "public"},
            {"latency_ms": True}, {"latency_ms": -1}, {"latency_ms": float("inf")},
            {"plan": {"skills": "unknown"}}, {"plan": {"skills": ["unknown"]}},
            {"plan": {"skills": ["bolt_to_tray"] * 2}}, {"plan": {"skills": [], "answer": 1}},
            {"plan": {"skills": [["nested"]]}},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                bad = copy.deepcopy(r)
                bad["predictions"][0].update(patch)
                bench.compare([bad])

    def test_duplicate_models_and_duplicate_json_fields(self):
        with self.assertRaisesRegex(ValueError, "Duplicate planner"):
            bench.compare([self.response, self.response])
        for text in ['{"plan":{"skills":[],"skills":[]}}', '{"latency_ms": NaN}']:
            with self.assertRaises(ValueError):
                bench.loads(text)

    def test_portable_packet_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out" / "cases.json"
            bench.save_json(path, self.packet)
            self.assertEqual(bench.loads(path.read_text()), self.packet)
            with self.assertRaises(FileExistsError):
                bench.save_json(path, {})


if __name__ == "__main__":
    unittest.main()
