import unittest

from data_pipeline.sim.playground import force_open, label, parent
from data_pipeline.sim.record import check_seed


class CaptureTests(unittest.TestCase):
    def test_parent_split_depends_on_original_scene(self):
        self.assertEqual(parent(10000), ("bolt_to_tray:10000", "validation"))
        self.assertEqual(parent(10002), ("bolt_to_tray:10002", "train"))
        for protected_seed in (0, 105, 1007):
            with self.assertRaises(ValueError):
                check_seed(protected_seed)

    def test_intervention_stops_on_reacquisition(self):
        self.assertTrue(force_open("delayed_close", "close", 11, False))
        self.assertFalse(force_open("delayed_close", "close", 12, False))
        self.assertTrue(force_open("missed_grasp", "lift", 11, False))
        self.assertFalse(force_open("missed_grasp", "close", 0, True))
        self.assertTrue(force_open("blocked_grasp", "close", 0, True))

    def test_only_verified_correction_after_last_failure_is_admitted(self):
        stages = ("descend", "close", "lift", "retry", "approach", "retry", "release")
        rows = [dict(step=t, stage=s, injected=t == 1) for t, s in enumerate(stages)]
        label(rows, "missed_grasp", True)
        self.assertEqual([r["step"] for r in rows if r["imitation_ok"]], [5, 6])
        self.assertEqual(rows[0]["segment"], "prefix")
        self.assertEqual(rows[1]["segment"], "intervention")
        label(rows, "missed_grasp", False)
        self.assertFalse(any(r["imitation_ok"] for r in rows))

    def test_untriggered_variant_and_abandoned_clean_attempt_are_masked(self):
        rows = [dict(step=i, stage=s, injected=False) for i, s in enumerate(("lift", "retry", "close"))]
        label(rows, "missed_grasp", True)
        self.assertFalse(any(r["imitation_ok"] for r in rows))
        label(rows, "clean", True)
        self.assertEqual([r["imitation_ok"] for r in rows], [False, True, True])


if __name__ == "__main__":
    unittest.main()
