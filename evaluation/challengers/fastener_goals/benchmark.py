"""Score an exported policy and its frozen parent on paired, authored development layouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from data_pipeline.sim import engine
from evaluation.challengers.fixture.benchmark import observe_goals
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE
from .export import export

ROOMS = ('office', 'workshop', 'industrial_bay', 'real_cell')
TASKS = ('lab_nut_sort', 'lab_ordered_fixture')
# Declare the disjoint fresh block before measuring any controller in it.
SEEDS = {'development': (46200, 46300), 'fresh': (46400, 46500)}


def encoded_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def episode(eng, env, policy, room, seed, identifier):
    env.configure_episode('three_view', 1200, None)
    env.render = True
    raw = env.reset(seed, options={'profile': 'public', 'room': room})
    if env._room_switch.shown != room:
        raise RuntimeError(f'Room {room!r} unavailable')
    start_hash = env.state_hash()
    initial = {name: env.part_pose(name)[0] for name in env.part_body}
    selected, contacts, scorer, stages = [], {}, [], []
    max_lift = dict.fromkeys(initial, 0.)
    action_hash = hashlib.sha256()
    applied_hash = hashlib.sha256()
    previous = None
    elapsed = calls = 0
    while True:
        step = env.step_count
        wire = eng.schema.encode_obs(env.spec, step, raw, 90)
        # Simulator identifiers are evaluator metadata. Drop them before dispatch.
        packet = {k: wire[k] for k in ('step', 'proprio', 'images', 'goal', 'instruction')}
        packet['episode_id'] = identifier
        if step == 0:
            image_hash = encoded_digest([packet['images'], packet['goal']])
        before = time.perf_counter()
        response = policy.act(packet)
        elapsed += time.perf_counter() - before
        calls += 1
        action_hash.update(bytes.fromhex(encoded_digest(response)))
        diag = policy.diagnostics()
        if not stages or stages[-1][1] != diag['stage']:
            stages.append([step, diag['stage']])
        if step == 0:
            for p in diag.get('placements', []):
                xy = p['source_xy']
                distances = {k: np.linalg.norm(pos[:2] - xy) for k, pos in initial.items()}
                matched = min(distances, key=distances.get)
                selected.append(dict(**p, nearest=matched, source_error_mm=round(1000*distances[matched], 2),
                                     seat_error_mm=round(1000*np.linalg.norm(np.asarray(env.seats[p['seat']].xy) - p['target_xy']), 2)))
        actions = eng.schema.parse_action(response)
        for i, action in enumerate(actions):
            env.render = i == len(actions) - 1
            target_before = env.target.copy()
            result = env.step(action)
            # Use the engine's post-limit commanded targets and include the terminal row.
            row = np.asarray([*(env.target - target_before), action.gripper], dtype="<f8")
            applied_hash.update(row.tobytes())
            ev = env.last_eval
            state = ([g.goal.part for g in ev.goals if g.met], ev.violations,
                     [g.wrong_seat for g in ev.goals], [g.pose_ok for g in ev.goals])
            if state != previous:
                scorer.append(dict(step=env.step_count, met=state[0], violations=state[1],
                                   wrong_seats=state[2], poses_ok=state[3]))
                previous = state
            for name in env._contact_parts():
                contacts.setdefault(name, env.step_count)
                if name in initial:
                    max_lift[name] = max(max_lift[name], env.part_pose(name)[0][2] - initial[name][2])
            if result.done:
                break
        if result.done:
            break
        raw = result.obs
    return dict(seed=seed, room=room, instruction=packet['instruction'], initial_state=start_hash,
                initial_images=image_hash, action_hash=action_hash.hexdigest(),
                applied_sha256=applied_hash.hexdigest(), calls=calls,
                in_process_act_s=round(elapsed, 4), steps=env.step_count, success=result.success,
                score=result.score, selected=selected, inventory=diag.get('inventory', []),
                reason=diag.get('grounding_reason') or diag.get('reason'),
                finished=diag.get('finished', []), stages=stages, first_contact=contacts,
                max_contact_lift_mm={k: round(1000*v, 1) for k, v in max_lift.items()},
                scorer_events=scorer, final=observe_goals(env))


def run(args):
    import cv2
    cv2.setNumThreads(1)
    eng = engine.load()
    os.environ['RC_WEIGHTS_DIR'] = str(args.release.resolve() / 'weights')
    with TemporaryDirectory() as tmp:
        build = export
        if args.combined:
            from evaluation.challengers.combined.export import export as build
        stage = build(Path(tmp) / 'source', args.release)
        sys.path.insert(0, str(stage))
        from fastener_goals.policy import FastenerPolicy
        from fixture.guarded import GuardedFixturePolicy
        challenger = FastenerPolicy
        if args.combined:
            from combined.policy import CombinedPolicy
            challenger = CombinedPolicy
        report = dict(bank=args.bank, challenger=challenger.__name__, engine=engine.provenance(eng), opencv=cv2.__version__,
                      authored_pack_sha256=hashlib.sha256(Path('configs/playground_tasks/fastener_skills.json').read_bytes()).hexdigest(),
                      source_sha256={str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(stage.rglob('*.py'))}, pairs=[])
        begin = time.perf_counter()
        for task, start in zip(TASKS, SEEDS[args.bank]):
            env = engine.task_env(eng, task)
            try:
                for i, room in enumerate(ROOMS):
                    seed = start + i
                    pair = dict(task=task)
                    for key, cls in [('frozen', GuardedFixturePolicy), ('challenger', challenger)]:
                        policy = cls()
                        policy.load()
                        pair[key] = episode(eng, env, policy, room, seed, 'episode')
                    for field in ('initial_state', 'initial_images', 'instruction'):
                        if pair['frozen'][field] != pair['challenger'][field]:
                            raise RuntimeError(f'Paired reset mismatch in {field}')
                    report['pairs'].append(pair)
                    report['wall_s'] = round(time.perf_counter() - begin, 2)
                    tmpfile = args.output.with_suffix('.tmp')
                    tmpfile.write_text(json.dumps(report, indent=2) + '\n')
                    tmpfile.replace(args.output)
                    row = pair['challenger']
                    print(task, seed, room, row['success'], row['score'], row['reason'], row['finished'], flush=True)
            finally:
                env.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bank', choices=SEEDS, required=True)
    cli.add_argument('--combined', action='store_true', help='Evaluate the composed release on both authored tasks')
    cli.add_argument('--release', type=Path, default=DEFAULT_RELEASE)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Choose a fresh output path')
    run(args)
