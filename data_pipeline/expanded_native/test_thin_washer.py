"""Regression checks for physical thin-washer fit and action-labelled collection."""

import os
import unittest
from contextlib import closing

from data_pipeline.expanded_native import thin_washer
from data_pipeline.sim import engine


class TestThinWasherPlan(unittest.TestCase):
    def test_declared_sizes_and_reachable_bores(self):
        sizes_by_position = {}
        for seed in thin_washer.TRAIN:
            parts, forks, _ = thin_washer.plan(seed)
            self.assertEqual({p["id"] for p in parts}, {"washer", "bolt", "nut"})
            washer = next(p for p in parts if p["id"] == "washer")
            targets = {(f[0], f[1]) for f in forks}
            self.assertIn(("washer", "tray"), targets)
            self.assertEqual(
                ("washer", "bore_m16") in targets, washer["part"] == "washer_m20"
            )
            point = tuple(washer["spawn"]["xy"])
            sizes_by_position.setdefault(point, set()).add(washer["part"])
        self.assertEqual(set(sizes_by_position), set(thin_washer.SPOTS))
        self.assertTrue(
            all(s == {"washer_m16", "washer_m20"} for s in sizes_by_position.values())
        )

    def test_excludes_frozen_and_heldout_seeds(self):
        for seed in (21860600, 21860623, 21860699, 21860740):
            with self.assertRaises(ValueError):
                thin_washer.plan(seed)


@unittest.skipUnless(
    os.environ.get("RC_ENGINE_DIR") and os.environ.get("RC_SAFETY_STOP") == "enforce",
    "Set RC_ENGINE_DIR and RC_SAFETY_STOP=enforce to exercise native contacts",
)
class TestNativeThinWasher(unittest.TestCase):
    def test_two_trays_and_physical_bore_from_shared_reset(self):
        from data_pipeline.expanded_native.collect import rollout

        eng = engine.load()
        for seed in (21860700, 21860701):
            _, forks, room = thin_washer.plan(seed)
            reset_hashes = set()
            for fork in forks:
                if fork[0] != "washer":
                    continue
                with self.subTest(seed=seed, seat=fork[1]):
                    with closing(thin_washer.environment(eng, seed, fork)) as env:
                        meta, journal = rollout(
                            eng,
                            env,
                            seed,
                            room,
                            "washer",
                            thin_washer.ThinWasherTeacher,
                        )
                    self.assertTrue(meta["accepted"], meta["rejection"])
                    self.assertTrue(meta["bilateral_contact_before_release"])
                    self.assertGreaterEqual(meta["verified_test_lift_m"], 0.025)
                    self.assertLessEqual(meta["substep_peaks"]["tcp_force_n"], 150.0)
                    self.assertLessEqual(
                        max(meta["max_distractor_displacement_m"].values()), 0.004
                    )
                    self.assertIn("release", journal["phase"])
                    self.assertTrue(
                        all(g["released"] and g["at_rest"] for g in meta["goals"])
                    )
                    reset_hashes.add(meta["initial_hash"])
            self.assertEqual(len(reset_hashes), 1)
