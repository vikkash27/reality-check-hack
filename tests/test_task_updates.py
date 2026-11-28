import copy
import unittest

from evaluation.task_updates.score import contrast, score


def make_panel():
    freeze = {"arms": {"champion": "before", "challenger": "after"}, "parents": []}
    observed = {"parents": []}
    for layout, (family, goals) in enumerate(
        (
            ("source", [("small", "tray"), ("large", "tray")]),
            ("destination", [("small", "tray"), ("small", "pocket")]),
        )
    ):
        specs = []
        parent = {"seed": 100 + layout, "family": family, "arms": {}}
        for part, seat in goals:
            specs.append(
                {
                    "parts": [{"id": "small"}, {"id": "large"}],
                    "instructions": [f"Place the {part} part in the {seat}"],
                    "goals": [{"part": part, "seat": seat}],
                }
            )
        freeze["parents"].append(
            {"seed": parent["seed"], "room": "office", "cases": specs}
        )
        for arm in freeze["arms"]:
            rows = []
            for variant, ((part, seat), spec) in enumerate(zip(goals, specs)):
                move = {"small": 0.0, "large": 0.0}
                move[part] = 80.0
                reset = dict.fromkeys(
                    ("physics", "images", "proprio"), str(layout) * 64
                )
                reset["goal"] = str(variant + 2) * 64
                rows.append(
                    {
                        "arm": arm,
                        "seed": parent["seed"],
                        "room": "office",
                        "layout": layout,
                        "variant": variant,
                        "instruction": spec["instructions"][0],
                        "goals": [[part, seat]],
                        "reset": reset,
                        "applied_sha256": str(variant + 4) * 64,
                        "stop": None,
                        "success": True,
                        "steps": 150,
                        "order_ok": True,
                        "hold": 6,
                        "violations": [],
                        "wrong_move_over_10mm": [],
                        "max_move_mm": move,
                        "first_touch": {part: 30},
                        "contact_ticks": {part: 50},
                        "final": [
                            {
                                "part": part,
                                "met": True,
                                "pose_ok": True,
                                "released": True,
                                "at_rest": True,
                                "wrong_seat": None,
                            }
                        ],
                    }
                )
            parent["arms"][arm] = {"rows": rows}
        observed["parents"].append(parent)
    return freeze, observed


class TestTaskUpdates(unittest.TestCase):
    def setUp(self):
        self.freeze, self.paired = make_panel()
        self.rows = self.paired["parents"][0]["arms"]["challenger"]["rows"]

    def report(self):
        return score(self.freeze, self.paired, "source")["by_family"]

    def test_complete_switch_and_retention(self):
        self.assertEqual(self.report()["source"]["updated_pairs"], 1)
        self.assertEqual(self.report()["destination"]["lost_requests"], 0)

    def test_decoy_touch_or_displacement_invalidates_success(self):
        original = copy.deepcopy(self.rows[0])
        for key, value in (
            ("contact_ticks", {"small": 50, "large": 1}),
            ("max_move_mm", {"small": 80, "large": 10.01}),
        ):
            with self.subTest(key=key):
                self.rows[0] = {**original, key: value}
                self.assertEqual(self.report()["source"]["lost_requests"], 1)
                self.assertEqual(self.report()["source"]["updated_pairs"], 0)

    def test_hold_stop_and_incomplete_release_stay_in_denominator(self):
        original = copy.deepcopy(self.rows[1])
        for failed in (
            {"success": False, "steps": 1200, "first_touch": {}},
            {"stop": "force", "success": False},
            {"final": [{**original["final"][0], "released": False}]},
        ):
            with self.subTest(failed=failed):
                self.rows[1] = {**original, **failed}
                result = self.report()["source"]
                self.assertEqual(
                    (
                        result["parents"],
                        result["updated_pairs"],
                        result["lost_requests"],
                    ),
                    (1, 0, 1),
                )
                self.assertEqual(result["new_stops"], int("stop" in failed))

    def test_identical_commands_do_not_prove_a_switch(self):
        self.rows[1]["applied_sha256"] = self.rows[0]["applied_sha256"]
        self.assertEqual(self.report()["source"]["updated_pairs"], 0)

    def test_missing_attempt_rejected(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "missing goal variant"):
            self.report()

    def test_mismatched_and_repeated_starts_rejected(self):
        self.rows[0]["reset"]["images"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "identical observations"):
            self.report()
        self.rows[0]["reset"]["images"] = "0" * 64
        for arm in self.paired["parents"][1]["arms"].values():
            for row in arm["rows"]:
                row["reset"]["physics"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "repeat a start"):
            self.report()

    def test_retained_task_loss_reported_separately(self):
        rows = self.paired["parents"][1]["arms"]["challenger"]["rows"]
        rows[0].update(success=False, steps=1200)
        result = self.report()
        self.assertEqual(result["source"]["updated_pairs"], 1)
        self.assertEqual(result["destination"]["lost_pairs"], 1)

    def test_truncated_attempt_invalidates_panel(self):
        self.rows[0]["success"] = False
        with self.assertRaisesRegex(ValueError, "missing terminal result"):
            self.report()

    def test_order_siblings_must_reverse_same_goals(self):
        a, b = ["nut", "seat"], ["bolt", "bore"]
        self.assertEqual(contrast([[a, b], [b, a]]), "order")
        with self.assertRaisesRegex(ValueError, "single change"):
            contrast([[a, b], [b, ["nut", "tray"]]])

    def test_frozen_request_mismatch_rejected(self):
        self.rows[0]["goals"] = self.rows[1]["goals"]
        with self.assertRaisesRegex(ValueError, "frozen task"):
            self.report()
