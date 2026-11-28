"""Replay an admitted correction and verify pre-action camera and command alignment."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import CONTROL_DT

from .benchmark import FORCE_GUARD_N, PACK, VIEWS, finger_contacts, observe, reset, rgb


def photos(observation):
    return np.stack([rgb(observation[key][view]) for key in ('images', 'goal') for view in VIEWS])


def sample(observation, env):
    opening = float(observation['proprio']['gripper'])
    expected = np.clip((env.data.qpos[env.grip_qadr] - env.grip_closed_q)
                       / (env.grip_open_q - env.grip_closed_q), 0., 1.)
    np.testing.assert_allclose(opening, expected, rtol=0, atol=1e-8)
    return np.array([*env.data.qpos[:6], opening], dtype=np.float32)


def replay(case, trajectory, cache, source, weights, settle_output):
    sys.path.insert(0, str(source.resolve()))
    os.environ['RC_WEIGHTS_DIR'] = str(weights.resolve())
    from transfer_dispatch.policy import TransferDispatchPolicy

    cv2.setNumThreads(1)
    policy = TransferDispatchPolicy()
    policy.load()
    text = case['spec']['instructions'][0]
    env = reset(case['spec'], case['seed'], case['room'])
    start_height = env.part_pose('part')[0][2]
    rows = {int(t): i for i, t in enumerate(cache['frame'])}
    repaired = []
    phases = []
    count = 0
    retry_transition = None
    first_contact = None
    first_secure_lift = None
    first_release = None
    time_origin = env.data.time
    clock_error = 0.
    previous_phase = None
    previous_opening_command = None
    try:
        while True:
            obs = observe(env, text)
            obs = {k: obs[k] for k in ('schema_version', 'step', 'instruction', 'images', 'goal', 'proprio')}
            obs['episode_id'] = 'anonymous'
            start = obs['step']
            assert start == env.step_count
            clock_error = max(clock_error, abs(env.data.time - time_origin - start * CONTROL_DT))
            state = sample(obs, env)
            np.testing.assert_array_equal(state[:6], np.asarray(obs['proprio']['joint_pos'], np.float32))
            if start in rows:
                i = rows[start]
                np.testing.assert_array_equal(photos(obs), cache['images'][i])
                np.testing.assert_array_equal(state, cache['state'][i])
                np.testing.assert_array_equal(cache['action'][i], trajectory['action'][start:start+6].astype(np.float32))
                count += 1
            cmds = schema.parse_action(policy.act(obs))
            phase = policy.diagnostics()['stage']
            if phase == 'retry' and retry_transition is None:
                retry_transition = start
            # The teacher describes its new stage after constructing the current
            # chunk. The first tick tagged retry still executes approach motion.
            if start in rows and retry_transition is not None and start > retry_transition and first_secure_lift is None:
                repaired.append(dict(frame=start, incoming_phase=previous_phase, outgoing_phase=phase,
                                     measured_gripper=float(state[6]),
                                     next_opening=float(cache['action'][rows[start], 0, 6])))
            for command in cmds:
                tick = env.step_count
                previous = env.target.copy()
                env.render = False
                result = env.step(command)
                applied = np.r_[env.target - previous, command.gripper]
                np.testing.assert_array_equal(applied, trajectory['action'][tick])
                np.testing.assert_array_equal(env.data.qpos[:6], trajectory['state'][tick+1])
                assert env.state_hash() == trajectory['hashes'][tick]
                phases.append(phase)
                contacts = finger_contacts(env, ('part',))['part']
                if contacts and first_contact is None:
                    first_contact = env.step_count
                if len(contacts) == 2 and env.part_pose('part')[0][2] - start_height >= .035 and first_secure_lift is None:
                    first_secure_lift = env.step_count
                if (first_secure_lift is not None and first_release is None and command.gripper > .5
                        and previous_opening_command is not None and previous_opening_command <= .5):
                    first_release = env.step_count
                previous_opening_command = command.gripper
                if result.done:
                    break
            previous_phase = phase
            if result.done:
                break
        np.testing.assert_array_equal(phases, trajectory['phase'])
        assert count == len(rows) and clock_error < 1e-7
        assert result.success and not env.protective_stop and env.safety_peaks['tcp_force_n'] < FORCE_GUARD_N
        assert retry_transition is not None and first_secure_lift is not None and first_release is not None
        assert repaired[0]['frame'] < first_contact <= first_secure_lift < first_release <= env.step_count
        assert all(goal.met and goal.released and goal.at_rest for goal in env.last_eval.goals)
        terminal = observe(env, text)
        with settle_output.open('xb') as handle:
            np.savez_compressed(handle, images=photos(terminal), state=sample(terminal, env), frame=env.step_count)
        return dict(seed=case['seed'], step_seconds=CONTROL_DT, clock_max_error_s=clock_error,
                    exact_rgb_state_windows=count, exact_applied_rows=env.step_count, row_shift=0,
                    retry_transition_frame=retry_transition, first_finger_contact=first_contact,
                    first_secure_lift=first_secure_lift,
                    first_release_command=first_release, settled_frame=env.step_count,
                    settled_observation_sha256=sha256(settle_output.read_bytes()).hexdigest(),
                    peak_force_n=env.safety_peaks['tcp_force_n'], correction_windows=repaired)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    for name in ('pack', 'episode', 'cache', 'source', 'weights', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if (args.pack / 'PUBLISHED_FROM').read_text().strip() != PACK or os.environ.get('RC_SAFETY_STOP') != 'enforce':
        raise ValueError('Recovery replay requires the pinned engine and protective stops')
    args.output.mkdir(parents=True, exist_ok=False)
    case = json.loads(args.episode.read_text())['case']
    with np.load(args.episode.with_name('trajectory.npz'), allow_pickle=False) as trajectory, np.load(args.cache, allow_pickle=False) as cache:
        report = replay(case, trajectory, cache, args.source, args.weights, args.output / 'settled-observation.npz')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
