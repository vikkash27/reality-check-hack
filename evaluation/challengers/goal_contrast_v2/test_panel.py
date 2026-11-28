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

    def test_development_camera_contradictions(self):
        from rc_engine import schema
        from panel import environment
        from transfer_dispatch.policy import TransferDispatchPolicy

        def decision(packet, text):
            policy = TransferDispatchPolicy()
            policy.load()
            action = policy.act(dict(packet, episode_id="anonymous", instruction=text))
            return policy.diagnostics()["placements"], any(any(a["values"]) for a in action["actions"])

        # Released development parent. The fresh frozen panel stays evaluation-only.
        for variant, destination in ((0, "tray"), (1, "hex_m36")):
            env = environment(2, variant)
            try:
                env.configure_episode("three_view", 1200, None)
                env.render = True
                raw = env.reset(918161, options=dict(profile="public", room="real_cell"))
                wire = schema.encode_obs(env.spec, 0, raw, 90)
                packet = {k: wire[k] for k in ("step", "images", "goal", "proprio")}
                chosen, moves = decision(packet, wire["instruction"])
                self.assertEqual([(p["size"], p["seat"]) for p in chosen], [(36, destination)])
                self.assertTrue(moves)
                # Hold images fixed and contradict the source or destination.
                texts = (["Place the M30 nut in the tray.", "Place the M36 nut in its matching hex pocket."]
                         if variant == 0 else ["Place the M36 nut in the tray."])
                for text in texts:
                    self.assertEqual(decision(packet, text), ([], False))
            finally:
                env.close()
