from argparse import Namespace
from unittest import TestCase
from unittest.mock import patch

from data_pipeline.sim.teacher import Phase

from . import ordered


class OrderedCollectionTest(TestCase):
    def test_reserved_parents_only(self):
        with self.assertRaisesRegex(ValueError, "training reservation"):
            ordered.collect_shard(Namespace(seeds=[21860600]), None)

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
