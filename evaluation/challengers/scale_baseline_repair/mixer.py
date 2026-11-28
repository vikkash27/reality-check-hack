"""Reconcile scripted IK state with the increments actually emitted by a mixer.

Only participant commands are used. This target tracker assumes no simulator TCP
or elbow speed scaling, just as the frozen IK executor does; the diagnosis
harness measures and rejects untracked scaling rather than reading env.target
back into the participant.
"""
import numpy as np

HOME = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, .615173307])
LIMITS = np.array([2*np.pi, 2*np.pi, np.deg2rad(160), 2*np.pi, 2*np.pi, 2*np.pi])
CHILDREN = ('original', 'baseline', 'executor', 'active', 'controller')


def controllers(root):
    """Visit only the live controller chain, without touching model parameters."""
    stack, seen = [root], set()
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        yield item
        stack.extend(getattr(item, key, None) for key in CHILDREN)


def synchronize(root, target, opening):
    for item in controllers(root):
        command = getattr(item, 'command', None)
        if isinstance(command, np.ndarray) and command.shape == (6,):
            item.command = target.copy()
        for name in ('opening', 'gripper'):
            value = getattr(item, name, None)
            if isinstance(value, (float, np.floating)):
                setattr(item, name, float(opening))


class Mixer:
    """Preserve duplicate-call semantics and track the transmitted joint target."""
    def __init__(self, executor, predict, arm='flux', reconcile=True):
        self.executor, self.predict = executor, predict
        self.arm, self.reconcile = arm, reconcile
        self.episode = None
        self.max_nominal_target_drift = 0.

    def act(self, obs):
        if obs['episode_id'] != self.episode:
            if obs['step'] != 0:
                raise ValueError('Mixer requires the episode reset')
            self.episode = obs['episode_id']
            self.target, self.history = HOME.copy(), {}
            self.expected = 0
        if obs['step'] in self.history:
            return self.history[obs['step']]
        if obs['step'] != self.expected:
            raise ValueError('Mixer received an unexpected step')
        pred = self.predict(obs) if self.arm == 'flux' else None
        response = self.executor.act(obs)
        actions = response.get('actions', [response])
        base = np.array([[*r['values'], r['gripper']] for r in actions], dtype=float)
        if self.arm == 'shadow':
            sent = base.copy()
        else:
            if self.arm == 'zero':
                pred = np.tile([0., 0., 0., 0., 0., 0., obs['proprio']['gripper']], (6, 1))
            sent = .8 * base + .2 * pred[np.minimum(np.arange(len(base)), 5)]
        if sent.shape != base.shape or not np.isfinite(sent).all():
            raise ValueError('Invalid mixed actions')
        if np.any(abs(sent[:, :6]) > .050001) or np.any((sent[:, 6] < 0) | (sent[:, 6] > 1)):
            raise ValueError('Mixed actions exceed the action boundary')
        for row in sent:
            self.target = np.clip(self.target + np.clip(row[:6], -.05, .05), -LIMITS, LIMITS)
        for item in controllers(self.executor):
            command = getattr(item, 'command', None)
            if isinstance(command, np.ndarray) and command.shape == (6,):
                self.max_nominal_target_drift = max(self.max_nominal_target_drift,
                                                   float(np.max(abs(command - self.target))))
        if self.reconcile and self.arm != 'shadow':
            synchronize(self.executor, self.target, sent[-1, 6])
        # Shadow returns the original object, retaining byte-for-byte action identity.
        result = response if self.arm == 'shadow' else dict(type='action_chunk', actions=[
            dict(type='joint_delta', values=row[:6].tolist(), gripper=float(row[6])) for row in sent])
        self.history[obs['step']] = result
        self.expected = obs['step'] + len(sent)
        return result

    def diagnostics(self):
        return self.executor.diagnostics()
