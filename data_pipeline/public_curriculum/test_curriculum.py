import tempfile
import unittest
from collections import Counter
from pathlib import Path

from .collect import run
from .protocol import FIXTURE, ROOMS, TRAY, cases
from .publish import publish
from .routing import routing


class PublicCurriculumTests(unittest.TestCase):
    def test_schedule(self):
        arms = {name: list(cases(name)) for name in ("train", "validation", "sealed")}
        all_seeds = set()
        for arm, count in (("train", 96), ("validation", 8), ("sealed", 32)):
            clean = [c for c in arms[arm] if c["variant"] == "clean"]
            seeds = {c["seed"] for c in clean}
            self.assertEqual(len(seeds), count)
            self.assertTrue(all_seeds.isdisjoint(seeds))
            all_seeds.update(seeds)
            self.assertEqual(
                Counter(c["task"] for c in clean),
                {TRAY: count // 2, FIXTURE: count // 2},
            )
            self.assertEqual(
                Counter(c["seed"] % 2 for c in clean if c["task"] == TRAY),
                {0: count // 4, 1: count // 4},
            )
            if arm in {"train", "sealed"}:
                for parity in (0, 1):
                    self.assertEqual(
                        set(
                            c["room"]
                            for c in clean
                            if c["task"] == TRAY and c["seed"] % 2 == parity
                        ),
                        set(ROOMS),
                    )
            groups = {c["parent"]: c for c in clean}
            for c in arms[arm]:
                if c["variant"] == "shift":
                    self.assertEqual(arm, "train")
                    self.assertEqual(abs(c["dx_m"]), 0.003)
                    self.assertEqual(
                        c["scene_group"], groups[c["parent"]]["scene_group"]
                    )
        self.assertEqual(len(arms["train"]) - 96, 24)

    def test_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Unplanned"):
                publish(Path(tmp), [next(cases("sealed"))], "bad")
            with self.assertRaisesRegex(ValueError, "Unplanned"):
                run((next(cases("sealed")), Path(tmp)))
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_wire_route(self):
        self.assertEqual(
            routing(
                "Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket."
            ),
            "fixture",
        )
        self.assertEqual(
            routing(
                "Insert the bolt nearer the tray into the hole that matches its size, then seat the nut in the hex pocket that matches its size."
            ),
            "fixture",
        )
        self.assertEqual(routing("Put the washer in the tray."), "washer_to_tray")
        self.assertEqual(routing("Drop the bolt into the tray."), "bolt_to_tray")
        self.assertEqual(routing("Pick it up."), "unknown")
