"""Run in the pack environment with the staged challenger first on PYTHONPATH."""
import unittest

from panel import ROOMS, spec
from rc_engine.tasks.tabletop import TableTask
from tray_choice import tray_selector


class Contract(unittest.TestCase):
    def test_all_stock_specs_load(self):
        for layout in range(len(ROOMS)):
            a, b = [spec(layout, i) for i in (0, 1)]
            self.assertEqual(a["parts"], b["parts"])
            self.assertNotEqual(a["goals"], b["goals"])
            self.assertNotEqual(a["instructions"], b["instructions"])
            for case in (a, b):
                TableTask.from_pack(case)

    def test_tray_intent(self):
        self.assertEqual(tray_selector("Place the M36 nut in the tray."), "m36")
        for text in ("Do not place the M36 nut in the tray.", "Place the M36 nut in its pocket.",
                     "Place the M36 nut in the tray then insert the bolt.", "Place the nut in the tray."):
            self.assertIsNone(tray_selector(text))
