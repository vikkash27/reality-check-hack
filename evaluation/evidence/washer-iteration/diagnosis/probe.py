"""Offline causal audit and exact recorded-action replay. Engine truth is evaluator-only."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[4]
LEARNER = Path('/Users/vikkash/.codex/worktrees/action-corrections/reality-check-hack')
DATA = LEARNER / '.local/action-corrections/pure-data-v1'
OUTPUT = PROJECT / '.local/washer-iteration/diagnosis'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def arrays(policy, images, state, text):
    from pure_policy import features
    value = features(images, state, text)
    for weight, bias in policy.layers[:-1]:
        value = np.maximum(value @ weight.T + bias, 0)
    weight, bias = policy.layers[-1]
    logits = (value @ weight.T + bias).reshape(-1, 4, 7)
    joints = np.tanh(logits[:, :, :6]) * .05
    opening = 1 / (1 + np.exp(-np.clip(logits[:, :, 6:], -30, 30)))
    raw = np.concatenate((joints, opening), axis=2)
    capped = raw.copy()
    capped[:, :, :6] = np.clip(joints, -.018, .018)
    return raw, capped


def error_report(predicted, label):
    difference = predicted[..., :6] - label[..., :6]
    return dict(joint_mae_rad=float(np.abs(difference).mean()),
                joint_rmse_rad=float(np.sqrt(np.square(difference).mean())),
                joint_p95_abs_rad=float(np.quantile(np.abs(difference), .95)),
                gripper_mae=float(np.abs(predicted[..., 6] - label[..., 6]).mean()))


def offline(policy):
    path = DATA / 'original300.npz'
    metadata = json.loads((DATA / 'original300-rows.json').read_text())
    original_fit = json.loads((LEARNER / '.local/action-corrections/v2/original-300/fit.json').read_text())
    washer_seeds = {r['seed'] for r in original_fit['parent_receipts'] if r['family'] == 'washer'}
    with np.load(path, allow_pickle=False) as data:
        chosen = np.flatnonzero(np.isin(data['seed'], list(washer_seeds)))
        images = data['images'][chosen]
        state = data['state'][chosen]
        label = data['action'][chosen, :4]
        instruction = data['instruction'][chosen]
        frame = data['frame'][chosen]
        seeds = data['seed'][chosen]
    raw, capped = np.empty_like(label), np.empty_like(label)
    for text in np.unique(instruction):
        rows = np.flatnonzero(instruction == text)
        raw[rows], capped[rows] = arrays(policy, images[rows], state[rows], str(text))
    phases = [metadata[int(i)]['sampling_phase'] for i in chosen]
    report = dict(data_sha256=digest(path), metadata_sha256=digest(DATA / 'original300-rows.json'),
                  windows=len(chosen), parents=len(set(seeds.tolist())), action_rows=len(chosen)*4,
                  phases=dict(Counter(phases)), label_joint_min_rad=float(label[..., :6].min()),
                  label_joint_max_rad=float(label[..., :6].max()),
                  label_gripper_range=[float(label[..., 6].min()), float(label[..., 6].max())],
                  label_joint_values_above_inference_cap_fraction=float(np.mean(np.abs(label[..., :6]) > .01800001)),
                  raw_values_above_cap_fraction=float(np.mean(np.abs(raw[..., :6]) > .01800001)),
                  raw_error=error_report(raw, label), dispatched_error=error_report(capped, label))
    report['phase_errors'] = {}
    for phase in sorted(set(phases)):
        subset = np.flatnonzero(np.asarray(phases) == phase)
        report['phase_errors'][phase] = dict(windows=len(subset), raw_error=error_report(raw[subset], label[subset]),
                                             capped_error=error_report(capped[subset], label[subset]))
    # Cross-scene interventions use real training images, matched at the initial window.
    starts = np.flatnonzero(frame == 0)
    interventions = []
    for first, second in zip(starts[:8], starts[1:9]):
        original = images[first:first+1].copy()
        reference_raw, reference = arrays(policy, original, state[first:first+1], str(instruction[first]))
        for name, part in [('current', slice(0,3)), ('goal', slice(3,6)), ('both', slice(0,6))]:
            swapped = original.copy()
            swapped[:,part] = images[second:second+1,part]
            alternative_raw, alternative = arrays(policy, swapped, state[first:first+1], str(instruction[first]))
            interventions.append(dict(target_seed=int(seeds[first]), source_seed=int(seeds[second]),
                exchanged=name, held_fixed='state, instruction, frame, other image half',
                pooled_input_l2=float(np.linalg.norm(swapped.astype(float)-original)),
                raw_joint_max_change_rad=float(np.max(np.abs(alternative_raw[...,:6]-reference_raw[...,:6]))),
                capped_joint_max_change_rad=float(np.max(np.abs(alternative[...,:6]-reference[...,:6]))),
                capped_gripper_max_change=float(np.max(np.abs(alternative[...,6]-reference[...,6])))))
    report['training_source_swaps'] = interventions
    dump(OUTPUT / 'training-audit.json', report)
    return report


def teacher_comparison():
    teacher_path = LEARNER / '.local/action-corrections/v3/first-dev-failure.json'
    teacher = json.loads(teacher_path.read_text())['teacher']
    model_path = PROJECT / '.local/release-2310/reproduced-v1/development/washer/trace.json'
    model = json.loads(model_path.read_text())
    applied = [row for packet in model['commands'] for row in packet['response']['actions']][:len(model['trace'])]
    joints = np.array([row['values'] for row in applied])
    labels = np.array([row['applied'][:6] for row in teacher['rows'][:len(joints)]])
    actual_command = np.cumsum(joints, axis=0)
    desired_command = np.cumsum(labels, axis=0)
    checkpoints = []
    for step in (1,4,8,16,24,32,48,60,66):
        if step > len(joints):
            continue
        observed = model['trace'][step-1]
        desired = teacher['rows'][step-1]
        target = np.array(observed['target_xyz'])
        ee = np.array(observed['ee_xyz'])
        teacher_ee = np.array(desired['ee'])
        checkpoints.append(dict(step=step, model_ee_world_m=ee.tolist(), teacher_ee_world_m=teacher_ee.tolist(),
            target_world_m=target.tolist(), model_palm_target_xy_error_mm=float(np.linalg.norm(ee[:2]-target[:2])*1000),
            teacher_palm_target_xy_error_mm=float(np.linalg.norm(teacher_ee[:2]-target[:2])*1000),
            ee_model_teacher_separation_mm=float(np.linalg.norm(ee-teacher_ee)*1000),
            accumulated_joint_error_rad=(actual_command[step-1]-desired_command[step-1]).tolist()))
    command = np.array([row['command'] for row in teacher['rows']])
    home = np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])
    delta = np.diff(np.vstack((home, command)), axis=0)
    all_labels = np.array([row['applied'][:6] for row in teacher['rows']])
    result = dict(teacher_trace_sha256=digest(teacher_path), model_trace_sha256=digest(model_path),
        same_initial_physics=json.loads(model_path.with_name('summary.json').read_text())['initial_hash']==teacher['initial'], teacher_initial_hash=teacher['initial'],
        label_commanded_target_difference_max_error_rad=float(np.max(np.abs(delta-all_labels))),
        aligned_step_action_mae_rad=float(np.mean(np.abs(joints-labels))),
        first_chunk_teacher_max_rad=float(np.max(np.abs(labels[:4]))),
        first_chunk_model_max_rad=float(np.max(np.abs(joints[:4]))),
        model_joint_values_at_cap_fraction=float(np.mean(np.isclose(np.abs(joints),.018,atol=1e-7))),
        teacher_joint_values_over_model_cap_fraction=float(np.mean(np.abs(labels)>.01800001)),
        teacher_success=teacher['success'], teacher_score=teacher['score'], teacher_steps=teacher['steps'],
        teacher_first_contact=teacher['first_part_contact'], checkpoints=checkpoints)
    dump(OUTPUT / 'trace-comparison.json',result)
    return teacher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, default=PROJECT / '.local/release-2310/reproduced-v1/weights')
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(PROJECT / 'evaluation/evidence/release-2310'))
    from pure_policy import PurePolicy
    os.environ['RC_WEIGHTS_DIR'] = str(args.weights)
    policy = PurePolicy()
    policy.load()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    report = offline(policy)
    teacher = teacher_comparison()
    print(json.dumps({key:report[key] for key in ('windows','parents','raw_error','dispatched_error','raw_values_above_cap_fraction','label_joint_values_above_inference_cap_fraction')},indent=2),flush=True)
    if args.replay:
        from replay import replay
        replay(policy,teacher,args.weights)


if __name__ == '__main__':
    main()
