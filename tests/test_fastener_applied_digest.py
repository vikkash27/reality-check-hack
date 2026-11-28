"""Guard the evaluator's distinction between proposed chunks and executed targets."""
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from evaluation.challengers.fastener_goals.benchmark import episode


class AppliedDigestTest(unittest.TestCase):
    def test_terminal_chunk_ignores_unsent_tail_and_uses_post_limit_target(self):
        def run(tail):
            env = Mock(step_count=0, part_body={}, target=np.zeros(6))
            env._room_switch.shown = 'office'
            env.last_eval = SimpleNamespace(goals=[], violations=[])
            env._contact_parts.return_value = []
            def step(action):
                env.target[0] += 0.012  # Command was clipped by the engine.
                env.step_count += 1
                return SimpleNamespace(done=True, success=False, score=0.)
            env.step.side_effect = step
            eng = Mock()
            eng.schema.encode_obs.return_value = dict(
                step=0, proprio={}, images={}, goal={}, instruction='Place the bolt.')
            eng.schema.parse_action.side_effect = lambda rows: [
                SimpleNamespace(values=row[:6], gripper=row[-1]) for row in rows]
            policy = Mock()
            policy.act.return_value = [[0.04, 0, 0, 0, 0, 0, 0.6], [tail, 0, 0, 0, 0, 0, 1]]
            policy.diagnostics.return_value = dict(stage='approach')
            with patch('evaluation.challengers.fastener_goals.benchmark.observe_goals', return_value={}):
                return episode(eng, env, policy, 'office', 1, 'anonymous')

        a, b = run(0.02), run(-0.02)
        expected = np.array([0.012, 0, 0, 0, 0, 0, 0.6], dtype='<f8')
        self.assertEqual(a['applied_sha256'], hashlib.sha256(expected.tobytes()).hexdigest())
        self.assertEqual(a['applied_sha256'], b['applied_sha256'])
        self.assertNotEqual(a['action_hash'], b['action_hash'])
