"""Check the independent replay auditor rejects incorrect contact and release evidence."""

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_pipeline.expanded_native import audit
from data_pipeline.sim import engine


class ReleaseWitnessTest(unittest.TestCase):
    def test_requires_both_pads_on_the_requested_part_before_opening(self):
        env = SimpleNamespace(bolt_points=lambda _: {"tip": np.array([0.3, 0.4, 0.1])})
        seat = SimpleNamespace(xy=[0.3, 0.4], top_z=0.12)
        args = (env, seat, "bolt")
        for inside, aperture in [({"washer"}, 1), ({"bolt"}, 0)]:
            with self.assertRaisesRegex(ValueError, "explicit opening"):
                audit.release_point(*args, inside, [0] * 6 + [aperture], 12)
        result = audit.release_point(*args, {"bolt"}, [0] * 6 + [1], 12)
        self.assertAlmostEqual(result["height_above_fixture_m"], -0.02)
        self.assertEqual(result["lateral_distance_to_bore_m"], 0.0)


PILOT = (
    Path(__file__).resolve().parents[2]
    / ".local/expanded-native/v2-ordered-tangent-first"
)


@unittest.skipUnless(
    (PILOT / "manifest.json").is_file()
    and os.environ.get("RC_SAFETY_STOP") == "enforce"
    and os.environ.get("RC_ENGINE_DIR"),
    "requires native engine and original ordered pilot",
)
class OrderedReplayTest(unittest.TestCase):
    def test_rejects_washer_release_metadata_mismatching_live_dynamics(self):
        ep = json.loads((PILOT / "report.json").read_text())["episodes"][0]
        rows = [
            r
            for r in json.loads((PILOT / "manifest.json").read_text())["windows"]
            if r["parent"] == ep["parent"]
        ]
        ep["release_geometry"]["washer"]["lateral_distance_to_bore_m"] += 0.001
        with self.assertRaisesRegex(ValueError, "recorded release geometry mismatch"):
            audit.audit_episode(engine.load(), PILOT, "ordered", ep, rows)


class NutSequenceLayoutTest(unittest.TestCase):
    def test_rejects_washer_and_prematurely_seated_nut(self):
        def part(shape, asset):
            return SimpleNamespace(part=SimpleNamespace(shape=shape, part_id=asset))

        bodies = {
            "bolt": part("bolt", "bolt_m24x70"),
            "nut": part("nut", "nut_m24"),
            "other": part("nut", "nut_m36"),
        }
        goals = [
            SimpleNamespace(part="bolt", seat="bore_m24", on=""),
            SimpleNamespace(part="nut", seat="hex_m24", on=""),
        ]
        env = SimpleNamespace(
            part_body=bodies,
            _parts=bodies,
            task=SimpleNamespace(ordered=True, goals=goals),
            evaluate=lambda: SimpleNamespace(
                goals=[SimpleNamespace(pose_ok=False), SimpleNamespace(pose_ok=True)]
            ),
        )
        with self.assertRaisesRegex(ValueError, "already occupied"):
            audit.nut_sequence_layout(env)
        bodies["other"] = part("washer", "washer_m33")
        with self.assertRaisesRegex(ValueError, "one bolt and two nuts"):
            audit.nut_sequence_layout(env)


class DerivedScalarTest(unittest.TestCase):
    def test_reports_roundoff_and_rejects_ninth_ulp(self):
        import math

        recorded = {"force": 36.0}
        ulp = math.ulp(recorded["force"])
        for n in (1, 8, 9):
            observed = {"force": recorded["force"] + n * ulp}
            delta = {"peaks": audit.metric_differences(recorded, observed)}
            self.assertEqual(delta["peaks"]["force"]["ulp_distance"], n)
            if n <= 8:
                audit.verify_derived_measurements(delta)
            else:
                with self.assertRaisesRegex(ValueError, '"ulp_distance": 9'):
                    audit.verify_derived_measurements(delta)

    def test_release_flags_and_steps_are_exact(self):
        delta = audit.metric_differences(
            {"bilateral": True, "step": 30}, {"bilateral": False, "step": 31}
        )
        with self.assertRaisesRegex(ValueError, "bilateral"):
            audit.verify_derived_measurements({"release": delta})
