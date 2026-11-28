"""Seed reservations, true starting posture, and physical admission of leaning bolts."""

import os
import unittest
from contextlib import closing

from data_pipeline.expanded_native import leaning_bolt
from data_pipeline.expanded_native.collect import rollout
from data_pipeline.sim import engine


class LeaningBoltTests(unittest.TestCase):
    def test_training_reservation(self):
        for seed in (21860799, 21860840, 21860600):
            with self.assertRaises(ValueError):
                leaning_bolt.plan(seed)
        planned = [leaning_bolt.plan(seed) for seed in leaning_bolt.SEEDS]
        self.assertEqual(
            {parts[0]["part"] for parts, _, _ in planned},
            {"bolt_m16x50", "bolt_m24x70"},
        )
        for parts, forks, _ in planned:
            self.assertEqual([part["id"] for part in parts], ["bolt", "nut", "washer"])
            self.assertEqual(parts[0]["spawn"]["pose"], "leaning")
            self.assertEqual(len(forks), 1)
            self.assertEqual(forks[0][0], "bolt")
            self.assertEqual(
                forks[0][1], parts[0]["part"].split("x")[0].replace("bolt", "bore")
            )

    @unittest.skipUnless(
        os.getenv("RC_ENGINE_DIR") and os.getenv("RC_SAFETY_STOP") == "enforce",
        "Requires native public engine and enforced safety",
    )
    def test_matching_bores_complete_with_bilateral_release(self):
        eng = engine.load()
        for seed in (21860800, 21860802, 21860810):
            with self.subTest(seed=seed):
                _, forks, room = leaning_bolt.plan(seed)
                with closing(leaning_bolt.environment(eng, seed, forks[0])) as env:
                    meta, journal = rollout(
                        eng, env, seed, room, "bolt", leaning_bolt.LeaningBoreTeacher
                    )
                    self.assertGreaterEqual(meta["hold_steps"], eng.HOLD_STEPS)
                self.assertTrue(meta["accepted"], meta["rejection"])
                self.assertTrue(meta["bilateral_contact_before_release"])
                self.assertGreaterEqual(meta["verified_test_lift_m"], 0.025)
                self.assertLessEqual(
                    max(meta["max_distractor_displacement_m"].values()), 0.004
                )
                self.assertLessEqual(meta["substep_peaks"]["tcp_force_n"], 150.0)
                self.assertTrue(meta["goals"][0]["at_rest"])
                self.assertTrue(meta["goals"][0]["released"])
                self.assertEqual(len(journal["action"]), meta["steps"])
