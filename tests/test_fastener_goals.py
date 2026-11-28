"""Regression checks on the participant renderer's unmodified development JPEGs."""
from collections import deque
import base64
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
CHALLENGERS = ROOT / 'evaluation/challengers'
EVIDENCE = CHALLENGERS / 'fastener_goals/evidence'


def observation(name):
    directory = EVIDENCE / (name + '-office-reset')
    packet = json.loads((directory / 'observation.json').read_text())
    for field in ('goal', 'images'):
        packet[field] = {role: base64.b64encode((directory / filename).read_bytes()).decode('ascii')
                         for role, filename in packet[field].items()}
    return dict(packet, episode_id='opaque')


class FastenerGoalsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
            import numpy as np
        except ImportError as exc:
            raise unittest.SkipTest('Native fastener tests require NumPy and OpenCV') from exc
        from contextlib import ExitStack
        cls.context = ExitStack()
        cls.addClassCleanup(cls.context.close)
        cls.context.enter_context(patch.object(sys, 'path', [str(CHALLENGERS), str(CHALLENGERS / 'vision_ik'),
                                                             str(ROOT / 'rc_sdk'), *sys.path]))
        from fastener_goals import grounding
        from fastener_goals.policy import FastenerPolicy
        from fixture.intent import route_instruction
        from hybrid.planner import plan_instruction
        cls.g = grounding
        cls.np = np
        cls.policy_class = FastenerPolicy
        cls.parse = staticmethod(route_instruction)
        cls.legacy = staticmethod(plan_instruction)

    def test_round_decoy_and_nut_are_distinguished_in_native_rgb(self):
        obs = observation('sort')
        self.assertFalse(self.legacy(obs['instruction']).skills)
        constraints, inventory, reason = self.g.ground(self.parse(obs['instruction']), obs)
        self.assertIsNone(reason)
        self.assertEqual([(p.kind, p.seat) for p in constraints], [('nut', 'tray')])
        nut, = constraints
        self.assertLess(self.np.linalg.norm(nut.part['xy'] - [.82755, -.24793]), .009)
        washer, = [c for c in inventory if c.kind == 'washer']
        self.assertGreater(nut.source.changed, .9)
        self.assertLess(washer.changed, .1)

    def test_ordered_sources_and_destinations_bind_before_motion(self):
        obs = observation('ordered')
        p = self.parse(obs['instruction'])
        self.assertTrue(p.ordered)
        constraints, inventory, reason = self.g.ground(p, obs)
        self.assertIsNone(reason)
        self.assertEqual([(c.kind, c.source.size, c.seat) for c in constraints],
                         [('nut', 30, 'hex_m30'), ('bolt', 16, 'bore_m16')])
        self.assertTrue(any(c.kind == 'bolt' and c.size == 24 and c.changed < .05 for c in inventory))
        self.assertLess(self.np.linalg.norm(constraints[1].part['xy'] - [.66380, -.27178]), .010)
        self.assertGreater(self.np.linalg.norm(constraints[0].target - constraints[1].target), .08)

    def test_spatial_selector_requires_agreement_with_goal_change(self):
        obs = observation('ordered')
        constraints, candidates, reason = self.g.ground(
            self.parse('Insert the bolt nearer the tray in its matching hole.'), obs)
        self.assertIsNone(reason)
        self.assertEqual(constraints[0].source.size, 16)
        step, = self.parse('Insert the bolt nearer the tray in its matching hole.').steps
        stationary = next(c for c in candidates if c.kind == 'bolt' and c.size == 24)
        self.assertIsNone(self.g.select(step, candidates, stationary.xy))

    def test_identical_tripod_images_produce_no_placement(self):
        obs = observation('ordered')
        for role in ('left', 'right'):
            obs['images'][role] = obs['goal'][role]
        constraints, _, reason = self.g.ground(self.parse(obs['instruction']), obs)
        self.assertFalse(constraints)
        self.assertIsNotNone(reason)

    def test_replayed_step_is_identical_and_failed_first_skill_stops_sequence(self):
        from hybrid.policy import hold
        from kinematics import HOME
        p = self.policy_class()
        p.parse, p.hold, p.home = self.legacy, hold, HOME
        obs = observation('ordered')
        first = p.act(obs)
        self.assertEqual(p.act(obs), first)
        self.assertEqual(len(p.pending), 1)
        p.active = SimpleNamespace(done=False, failed=True, stage='failed', reason='empty grasp')
        p.act(dict(obs, step=len(first['actions'])))
        self.assertEqual(p.pending, deque())
        self.assertEqual(p.stage, 'await_score')
        self.assertFalse(p.finished[-1]['done'])
