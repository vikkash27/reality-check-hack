"""Matched public development diagnosis; simulator truth is logging only."""
import argparse
import base64
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    sys.path.insert(0, str(args.loader))
    from scale_public.protocol import stock
    mod = stock()
    # Verify the frozen teacher and calibration before selecting either source.
    mod.verify_inputs()
    import cv2
    from data_pipeline.sim import engine
    cv2.setNumThreads(1)
    eng = engine.load()
    sys.path.insert(0, str(args.source))
    module, name = json.loads((args.source / 'manifest.json').read_text())['entry_point'].split(':')
    policy = getattr(importlib.import_module(module), name)()
    policy.load()
    mixer = None
    if args.mix:
        from .mixer import Mixer
        student = None
        if args.mix == 'flux':
            spec = importlib.util.spec_from_file_location('frozen_student', args.student_module)
            model = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(model)
            student = model.Student(args.weights / 'flux.npz')
        mixer = Mixer(policy, student.predict if student else None, args.mix, args.reconcile)
        policy = mixer
    i = args.index
    case = dict(seed=args.seed, task='bolt_to_tray' if i < 2 else 'bolt_and_nut_to_fixture',
                room=('office', 'workshop', 'industrial_bay', 'real_cell')[i], dx_m=0)
    env = mod.make_env(eng, case)
    env.render = True
    trace, changes, action_hash = [], [], hashlib.sha256()
    max_target_error = 0.
    try:
        raw = mod.reset(env, case)
        initial = env.state_hash()
        positions = {n: env.part_pose(n)[0].copy() for n in env.part_body}
        pads = {i for i in range(env.model.ngeom)
                if (env.model.geom(i).name or '').endswith(('left_pad1', 'right_pad1'))}
        while True:
            packet = eng.schema.encode_obs(env.spec, env.step_count, raw, 90)
            packet.pop('task_id', None)
            packet['episode_id'] = 'episode'
            if not trace:
                cameras = {group: {k: hashlib.sha256(base64.b64decode(v)).hexdigest()
                                   for k, v in packet[group].items()} for group in ('images', 'goal')}
            response = policy.act(packet)
            diag = policy.diagnostics()
            phase = diag.get('stage', diag.get('route', 'unknown'))
            if not changes or phase != changes[-1]['phase']:
                changes.append(dict(step=env.step_count, phase=phase, diagnostic=diag))
            rows = eng.schema.parse_action(response)
            for j, cmd in enumerate(rows):
                before = env.target.copy()
                env.render = j == len(rows) - 1
                result = env.step(cmd)
                applied = np.r_[env.target - before, cmd.gripper]
                action_hash.update(np.asarray(applied, dtype='<f8').tobytes())
                contacts = set()
                for c in env.data.contact[:env.data.ncon]:
                    if c.dist > 0:
                        continue
                    for a, b in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                        if a in pads and b in env._geom_part:
                            contacts.add(env._geom_part[b])
                goals = {g.goal.part: dict(gain_m=float(env.part_pose(g.goal.part)[0][2] - positions[g.goal.part][2]),
                         distance_m=float(g.distance), met=bool(g.met), pose=bool(g.pose_ok),
                         released=bool(g.released), pad=g.goal.part in contacts) for g in env.last_eval.goals}
                trace.append(dict(step=env.step_count, phase=phase, gripper=float(raw.gripper), goals=goals))
                raw = result.obs
                if result.done:
                    break
            if mixer and not result.done:
                max_target_error = max(max_target_error, float(np.max(abs(env.target - mixer.target))))
            if result.done:
                break
        report = dict(case=case, source=str(args.source), initial_hash=initial,
                      reset_camera_sha256=cameras, applied_sha256=action_hash.hexdigest(),
                      terminal_hash=env.state_hash(), steps=env.step_count, success=bool(result.success),
                      score=float(result.score), protective_stop=env.protective_stop,
                      stages=changes, goals={})
        if mixer:
            report.update(mix=args.mix, reconcile=args.reconcile,
                          max_tracked_target_error_rad=max_target_error,
                          max_nominal_target_drift_rad=mixer.max_nominal_target_drift)
        for name in trace[0]['goals']:
            rows = [r['goals'][name] for r in trace]
            first = lambda predicate: next((r['step'] for r in trace if predicate(r['goals'][name])), None)
            report['goals'][name] = dict(first_pad=first(lambda r: r['pad']),
                first_contact_lift_10mm=first(lambda r: r['pad'] and r['gain_m'] >= .01),
                first_contact_lift_55mm=first(lambda r: r['pad'] and r['gain_m'] >= .055),
                first_met=first(lambda r: r['met']), max_gain_m=max(r['gain_m'] for r in rows),
                min_distance_m=min(r['distance_m'] for r in rows), final=rows[-1])
        if args.prior:
            prior = json.loads(args.prior.read_text())
            keys = ('initial_hash', 'reset_camera_sha256', 'applied_sha256', 'terminal_hash',
                    'steps', 'score', 'success', 'protective_stop')
            report['frozen_replay_equal'] = {k: report[k] == prior[k] for k in keys}
            if not all(report['frozen_replay_equal'].values()):
                raise ValueError(report['frozen_replay_equal'])
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2) + '\n')
        print(args.seed, report['success'], report['score'], report['goals'], flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--loader', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--index', type=int, choices=range(4), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prior', type=Path)
    p.add_argument('--mix', choices=('shadow', 'zero', 'flux'))
    p.add_argument('--reconcile', action='store_true')
    p.add_argument('--weights', type=Path)
    p.add_argument('--student-module', type=Path)
    run(p.parse_args())
