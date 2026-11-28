"""Cheap checks that protect the panel partition and observation parser."""

import unittest

from .panel import SPLITS, parent_cases, task_for
from .request import parse


class PanelTests(unittest.TestCase):
    def test_variants_stay_with_disjoint_parents_and_holdout_rooms(self):
        all_seeds = set()
        other_rooms = set()
        for split in SPLITS:
            parents = list(parent_cases(split))
            seeds = {p["seed"] for p in parents}
            self.assertFalse(all_seeds & seeds)
            all_seeds.update(seeds)
            rooms = {p["room"] for p in parents}
            if split == "final":
                self.assertFalse(other_rooms & rooms)
            else:
                other_rooms.update(rooms)
            for parent in parents:
                for index, row in enumerate(parent["records"]):
                    self.assertTrue(row["id"].startswith(str(parent["seed"])))
                    request = parse(row["instruction"])
                    self.assertEqual(request.source_prompt, row["source_prompt"])
                    self.assertEqual(request.seat_prompt, row["seat_prompt"])
                    task = task_for(parent, row["goal_index"])
                    self.assertEqual(task["parts"], parent["parts"])
                    self.assertEqual(row["expected"] is None, index == 3)
                    if index == 3:
                        self.assertNotEqual(request.seat, task["goals"][0]["seat"])
