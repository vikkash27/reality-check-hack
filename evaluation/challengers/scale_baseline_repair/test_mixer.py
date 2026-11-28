"""Contract regression for a mixer feeding a stateful commanded-target controller."""
import unittest
from types import SimpleNamespace

import numpy as np

from .mixer import HOME, Mixer


class Executor:
    def __init__(self):
        self.command = HOME.copy()
        self.active = SimpleNamespace(command=HOME.copy())
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        self.command += .06
        self.active.command += .06
        self.last = dict(type='action_chunk', actions=[
            dict(type='joint_delta', values=[.01]*6, gripper=0.) for _ in range(6)])
        return self.last


def obs(step):
    return dict(episode_id='a', step=step, proprio=dict(gripper=.5))


class CommandTracking(unittest.TestCase):
    def test_two_chunks_follow_sent_targets_and_duplicate_is_idempotent(self):
        executor = Executor()
        mixer = Mixer(executor, None, 'zero')
        response = mixer.act(obs(0))
        np.testing.assert_allclose(executor.command, HOME + .048)
        np.testing.assert_allclose(executor.active.command, mixer.target)
        self.assertEqual(response['actions'][0]['gripper'], .1)
        self.assertIs(mixer.act(obs(0)), response)
        self.assertEqual(executor.calls, 1)
        mixer.act(obs(6))
        np.testing.assert_allclose(executor.command, HOME + .096)
        np.testing.assert_allclose(executor.active.command, mixer.target)

    def test_unreconciled_control_reproduces_accumulating_error(self):
        executor = Executor()
        mixer = Mixer(executor, None, 'zero', reconcile=False)
        mixer.act(obs(0))
        mixer.act(obs(6))
        np.testing.assert_allclose(executor.command - mixer.target, [.024]*6)

    def test_shadow_retains_original_response_and_commands(self):
        executor = Executor()
        mixer = Mixer(executor, None, 'shadow')
        self.assertIs(mixer.act(obs(0)), executor.last)
        np.testing.assert_allclose(executor.command, mixer.target)

    def test_missing_steps_fail_instead_of_restarting_from_measurement(self):
        mixer = Mixer(Executor(), None, 'zero')
        mixer.act(obs(0))
        with self.assertRaisesRegex(ValueError, 'unexpected step'):
            mixer.act(obs(12))


if __name__ == '__main__':
    unittest.main()
