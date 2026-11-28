"""Paired continuation of a direct policy with exactly 5% corrected windows."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from training.pure_vla.fit import error, load_data
from training.pure_vla.model import load_policy, tokenize


SOURCE = '093539de0c5633194670ddb1399b03bbd2d8956c574f8a2d0995d84199b58cfb'
DEVELOPMENT = {7688102, 7688103, 7688104, 7688105}
REPLACEMENT = .05


def read_admitted(path, source, device):
    manifest = json.loads(path.read_text())
    original = json.loads((source / 'original300-rows.json').read_text())
    original_seeds = {row['seed'] for row in original}
    original_groups = {row['scene_group'] for row in original}
    arrays = {k: [] for k in ('images', 'state', 'action', 'tokens')}
    descriptions = []
    for entry in manifest['parents']:
        local = path.parent / entry['file']
        if sha256(local.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Correction file changed: {local}')
        parent = entry['scene_group']
        seed = entry['seed']
        if seed in DEVELOPMENT | original_seeds or parent in original_groups:
            raise ValueError('Recovery parent overlaps generic or development data')
        settle = path.parent / entry['settled_file']
        if sha256(settle.read_bytes()).hexdigest() != entry['settled_sha256']:
            raise ValueError('Settled outcome proof changed')
        with np.load(settle, allow_pickle=False) as terminal:
            if terminal['images'].shape != (6, 24, 40, 3) or terminal['images'].dtype != np.uint8:
                raise ValueError('Missing genuine terminal RGB views')
            if int(terminal['frame']) != entry['settled_frame']:
                raise ValueError('Settled observation tick changed')
        with np.load(local, allow_pickle=False) as part:
            frames = part['frame'].tolist()
            if frames != entry['frames'] or len(set(frames)) != len(frames):
                raise ValueError('Recovery frames changed or overlap')
            if set(part['instruction'].reshape(-1).tolist()) != {entry['instruction']}:
                raise ValueError('Recovery instruction changed')
            n = len(frames)
            if not n or part['images'].shape != (n, 6, 24, 40, 3) or part['images'].dtype != np.uint8:
                raise ValueError('Unexpected recovery RGB')
            if part['state'].shape != (n, 7) or part['action'].shape != (n, 6, 7):
                raise ValueError('Unexpected measured state or action shape')
            state, action = part['state'], part['action']
            if state.dtype != np.float32 or action.dtype != np.float32 or not np.isfinite(state).all() or not np.isfinite(action).all():
                raise ValueError('Invalid numeric label')
            if min(frames) < entry['first_corrective_frame'] or max(frames) + 6 > entry['settled_frame']:
                raise ValueError('Correction extends outside the successful demonstrated interval')
            if np.max(np.abs(action[..., :6])) > .050001 or np.any((action[..., 6] < 0) | (action[..., 6] > 1)):
                raise ValueError('Recovery command outside event contract')
            for k in ('images', 'state', 'action'):
                arrays[k].append(part[k])
            arrays['tokens'].append(np.repeat([tokenize(entry['instruction'])], n, axis=0))
            descriptions.extend((seed, parent, frame) for frame in frames)
    if not descriptions or len({(group, frame) for _, group, frame in descriptions}) != len(descriptions):
        raise ValueError('Empty or duplicate recovery labels')
    return {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in arrays.items()}, descriptions


def schedules(phases, repairs, steps, batch, seed):
    eligible = np.flatnonzero(phases != 'retry')
    generic_rng, replacement_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    total = steps * batch
    base = np.concatenate([generic_rng.permutation(eligible) for _ in range((total + len(eligible) - 1) // len(eligible))])[:total]
    groups = sorted({parent for _, parent, _ in repairs})
    by_parent = [np.array([i for i, (_, member, _) in enumerate(repairs) if member == parent]) for parent in groups]
    slots = np.sort(replacement_rng.choice(total, round(total * REPLACEMENT), replace=False))
    # Use equal representation by physical parent, then cycle their observed frames.
    selected = []
    active = [[] for _ in groups]
    while len(selected) < len(slots):
        for index in replacement_rng.permutation(len(groups)):
            if not active[index]:
                active[index] = replacement_rng.permutation(by_parent[index]).tolist()
            selected.append(active[index].pop())
    treated = base.copy()
    treated[slots] = len(phases) + np.asarray(selected[:len(slots)])
    return base.reshape(steps, batch), treated.reshape(steps, batch), slots, eligible


def fit(checkpoint, arrays, schedule, output, device, seed):
    torch.manual_seed(seed)
    model = load_policy(checkpoint, device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(schedule), eta_min=.00005)
    start = perf_counter()
    loss_log = []
    for step, batch in enumerate(schedule, 1):
        ids = torch.as_tensor(batch, device=device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(arrays['images'][ids], arrays['tokens'][ids], arrays['state'][ids])
        loss = error(pred, arrays['action'][ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        decay.step()
        if step in (1, len(schedule)) or step % 200 == 0:
            loss_log.append(dict(update=step, loss=float(loss.detach())))
    if device == 'mps':
        torch.mps.synchronize()
    seconds = perf_counter() - start
    output.mkdir()
    target = output / 'model.pt'
    torch.save(dict(format='pure-vla-1', model=model.state_dict()), target)
    prior = load_policy(checkpoint)
    saved = load_policy(target)
    changed = sum(int(torch.count_nonzero(a.detach() != b.detach())) for a, b in zip(prior.parameters(), saved.parameters()))
    if changed == 0 or not torch.equal(prior.state_mean, saved.state_mean) or not torch.equal(prior.state_scale, saved.state_scale):
        raise ValueError('The fit must update motion weights with fixed state normalisation')
    return dict(sha256=sha256(target.read_bytes()).hexdigest(), changed_parameters=changed,
                fit_seconds=seconds, loss_log=loss_log, samples_per_second=schedule.size / seconds)


def main():
    p = argparse.ArgumentParser()
    for name in ('checkpoint', 'data', 'admission', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--seed', type=int, default=17834611)
    args = p.parse_args()
    if sha256(args.checkpoint.read_bytes()).hexdigest() != SOURCE:
        raise ValueError('Unexpected parent checkpoint')
    generic, groups, phases, _, original_digests = load_data(args.data, ['original300'], args.device)
    recovery, repairs = read_admitted(args.admission, args.data, args.device)
    data = {k: torch.cat((generic[k], recovery[k]), dim=0) for k in generic}
    control, treated, slots, eligible = schedules(phases, repairs, args.steps, args.batch, args.seed)
    np.testing.assert_array_equal(np.flatnonzero(control.ravel() != treated.ravel()), slots)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(initial_checkpoint=SOURCE, admission_sha256=sha256(args.admission.read_bytes()).hexdigest(),
                   original_digests=original_digests, seed=args.seed, device=args.device, torch=str(torch.__version__),
                   optimizer='AdamW 0.0003 cosine to 0.00005, clip norm 5, decay 0.001, fp32',
                   updates=args.steps, batch=args.batch, sample_draws=int(control.size),
                   same_generic_draws=int(control.size-len(slots)), generic_windows=len(eligible),
                   generic_parent_count=len(set(groups[eligible])), recovery_draws=len(slots),
                   recovery_fraction=len(slots)/control.size, unique_recovery_windows=len(repairs),
                   recovery_parents=dict(Counter(parent for _, parent, _ in repairs)),
                   recovery_draws_by_parent=dict(Counter(repairs[i][1] for i in treated.ravel()[slots]-len(phases))),
                   paired_development_seeds=sorted(DEVELOPMENT), arms={})
    for name, schedule in (('control', control), ('recovery', treated)):
        metrics = fit(args.checkpoint, data, schedule, args.output / name, args.device, args.seed)
        receipt['arms'][name] = dict(metrics, schedule_sha256=sha256(schedule.astype('<i8').tobytes()).hexdigest())
        print(name, json.dumps(receipt['arms'][name]), flush=True)
    (args.output / 'report.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
