import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_pipeline.transfer_world.catalog import cases
from infra.modal.isaac_randomized import selected, upstream
from infra.modal.isaac_randomized_worker import material


class SeededRenderingTests(unittest.TestCase):
    def test_parents_are_disjoint_from_sealed_final(self):
        parents = selected(cases())
        self.assertEqual(len({c.case_id for c in parents}),8)
        self.assertEqual(sum(c.split=="development" for c in parents),6)
        self.assertEqual({c.family for c in parents if c.split=="validation"},{"peg_socket"})
        self.assertTrue(all(c.feasible and c.split!="final" for c in parents))

    def test_appearance_is_reproducible_and_varies_within_and_across_parents(self):
        self.assertEqual(material(60000,"warm"),material(60000,"warm"))
        self.assertNotEqual(material(60000,"warm"),material(60000,"cool"))
        self.assertNotEqual(material(60000,"warm"),material(60101,"warm"))

    def test_unpinned_worker_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"worker.py"
            p.write_text("different implementation")
            with patch.dict("infra.modal.isaac_randomized.PINNED",{"worker.py":"placeholder"}):
                with self.assertRaises(ValueError):
                    upstream(p.parent,p.name)
