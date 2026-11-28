"""Run with the native engine Python and cv413 as documented in README."""
from unittest import TestCase
from unittest.mock import patch
from data_pipeline.sim.playground import load_policy, REPO
from evaluation.kazy_release import CODE, MODEL

baseline = load_policy(REPO / ".local/releases/kazy" / f"{CODE}-{MODEL}")
from .washer import WasherTray, route


class Guards(TestCase):
    def test_route(self):
        self.assertEqual(route("Put the washer in the tray."), "washer")
        self.assertEqual(route("Pick up the bolt and place it in the tray."), "bolt")
        for text in ("Seat the washer on the bolt.", "Put the washer in the hole near the tray.",
                     "Put the nut in its hex pocket.", "Put the larger bolt and nut in the tray."):
            self.assertEqual(route(text), "hold")

    def test_bolt_is_exact_delegate(self):
        test = WasherTray()
        pkt = {"instruction":"Carry the bolt over to the tray."}
        marker = object()
        with patch.object(type(baseline), "advance", return_value=marker) as original:
            self.assertIs(test.advance(pkt), marker)
            original.assert_called_once_with(pkt)

    def test_unsupported_instruction_holds(self):
        test = WasherTray()
        a = test.advance({"instruction":"Seat the washer above the hole."})
        self.assertTrue(all(row["values"] == [0.] * 6 and row["gripper"] == 1. for row in a["actions"]))
