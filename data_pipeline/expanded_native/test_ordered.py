from argparse import Namespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from data_pipeline.sim.teacher import Phase

from . import ordered


class OrderedCollectionTest(TestCase):
    def test_reserved_parents_only(self):
        with self.assertRaisesRegex(ValueError, "training reservation"):
            ordered.collect_shard(Namespace(seeds=[21860600]), None)

    def test_size_balance_and_first_wave(self):
        self.assertEqual({ordered.size_for(s) for s in range(21860900, 21860916)}, {24})
        sizes = [ordered.size_for(s) for s in range(21860916, 21860940)]
        self.assertEqual([sizes.count(size) for size in (16, 24, 30)], [8, 8, 8])

    def test_rejects_dropped_part_across_phase_boundary(self):
        phases = np.array(
            [
                "washer.lift",
                "washer.transfer",
                "washer.transfer",
                "washer.align_release",
                "washer.align_release",
                "washer.release",
                "bolt.lift",
                "bolt.settle",
                "bolt.release",
            ]
        )
        contact = np.ones((len(phases), 2), dtype=bool)
        contact[1:4, 0] = False
        action = np.zeros((len(phases), 7))
        action[[5, 8], 6] = 1.0
        meta = {
            "release_geometry": {
                part: {"step": i, "bilateral_before_open": True}
                for part, i in (("washer", 5), ("bolt", 8))
            }
        }
        journal = {"phase": phases, "action": action, "bilateral": contact}
        result = ordered.transport_grasp(meta, journal)
        self.assertFalse(result["washer"]["accepted"])
        self.assertEqual(result["washer"]["maximum_consecutive_missed_contacts"], 3)
        self.assertTrue(result["bolt"]["accepted"])
        contact[1, 0] = True
        self.assertTrue(ordered.transport_grasp(meta, journal)["washer"]["accepted"])
        contact[4, 0] = False
        self.assertFalse(
            ordered.transport_grasp(meta, journal)["washer"]["held_at_open"]
        )

    def test_handoff_after_release(self):
        phases = [
            Phase(name, 1) for name in ("align_release", "release", "retreat", "hold")
        ]
        with patch.object(
            ordered.assembly.SequenceRingTeacher, "_plan", return_value=phases
        ):
            teacher = object.__new__(ordered.HandoffRingTeacher)
            self.assertEqual(
                [p.name for p in teacher._plan()], ["align_release", "release", "hold"]
            )
