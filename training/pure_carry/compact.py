"""Controlled terminal-supervision repair on the unchanged six-view action architecture."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from training.pure_vla.model import load_policy, tokenize

BASE = '093539de0c5633194670ddb1399b03bbd2d8956c574f8a2d0995d84199b58cfb'
COMPACT_INPUT = '9a9b1c0078b9c2a2f5e05f0357ae2056b0ec3b850a0f301055e57f19c05e41f9'
ORIGINAL = '71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077'


def small(views):
    return np.stack([np.asarray(Image.fromarray(image).resize((40, 24), Image.Resampling.BILINEAR)) for image in views])


def load_windows(root, original):
    manifest = json.loads((root / 'manifest.json').read_text())
    assert manifest['index_sha256'] == ORIGINAL
    records = [r for r in manifest['records'] if r['split'] == 'train']
    assert len(records) == 300 and len({r['scene_group'] for r in records}) == 300
    archive = original / 'original300.npz'
    if sha256(archive.read_bytes()).hexdigest() != COMPACT_INPUT:
        raise ValueError('Original cloud compact dataset changed')
    with np.load(archive, allow_pickle=False) as z:
        old = {k: z[k] for k in ('images', 'state', 'action')}
        old['tokens'] = np.asarray([tokenize(t) for t in z['instruction']])
    old['mask'] = np.ones(old['action'].shape[:2], bool)
    terminal = {k: [] for k in old}
    seen = []
    for row in records:
        p = root / row['file']
        if sha256(p.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Changed spatial data')
        with np.load(p, allow_pickle=False) as z:
            t = z['frame']
            end = int(row['steps'])
            keep = (end - t < 16)
            goal = small(z['goal'])
            for i in np.flatnonzero(keep):
                terminal['images'].append(np.concatenate((small(z['current'][i]), goal)))
                terminal['action'].append(z['actions'][i])
                terminal['state'].append(z['state'][i])
                terminal['mask'].append(z['mask'][i])
                terminal['tokens'].append(tokenize(str(z['instruction'])))
                seen.append((row['seed'], int(t[i])))
    count = len(old['action'])
    arrays = {k: torch.as_tensor(np.concatenate((v, np.asarray(terminal[k]))), device='cuda') for k, v in old.items()}
    return arrays, count, seen


def train(data, ids, base, directory):
    model = load_policy(base, 'cuda').train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.001, fused=True)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, len(ids), eta_min=.00005)
    start = monotonic()
    for step, batch in enumerate(ids, 1):
        ix = torch.as_tensor(batch, device='cuda')
        target, valid = data['action'][ix], data['mask'][ix]
        pred = model(data['images'][ix], data['tokens'][ix], data['state'][ix])
        joint = F.smooth_l1_loss(pred[..., :6]/.05, target[..., :6]/.05, beta=.1, reduction='none').mean(-1)
        aperture = F.binary_cross_entropy(pred[..., 6], target[..., 6], reduction='none')
        loss = ((joint + aperture) * valid).sum() / valid.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        decay.step()
        if step in (1, 200, len(ids)):
            print(json.dumps(dict(arm=directory.name, update=step, loss=float(loss.detach()), gpu=torch.cuda.get_device_name())), flush=True)
    torch.cuda.synchronize()
    directory.mkdir()
    out = directory / 'model.pt'
    torch.save(dict(format='pure-vla-1', model=model.state_dict()), out)
    return dict(sha256=sha256(out.read_bytes()).hexdigest(), seconds=monotonic()-start, steps=len(ids))


def main():
    p = argparse.ArgumentParser()
    for name in ('spatial', 'original', 'base', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    assert sha256(args.base.read_bytes()).hexdigest() == BASE
    data, n, rows = load_windows(args.spatial, args.original)
    rng = np.random.default_rng(601287)
    # Cycling makes every generic and late window observable to its assigned arm.
    draws = 600 * 128
    control = np.concatenate([rng.permutation(n) for _ in range(draws//n + 1)])[:draws]
    treated = control.copy()
    slots = rng.choice(draws, draws//10, replace=False)
    extra = np.concatenate([rng.permutation(len(rows)) for _ in range(len(slots)//len(rows)+1)])[:len(slots)]
    treated[slots] = n + extra
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(base=BASE, compact_input_sha256=COMPACT_INPUT, train_parents=300, terminal_parent_count=len({r[0] for r in rows}),
                  terminal_windows=len(rows), generic_windows=n, terminal_draws=len(slots), draws=draws,
                  terminal_data_hash=sha256(json.dumps(rows).encode()).hexdigest(), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), optimizer='AdamW 0.0003 cosine to 0.00005, batch 128, clip norm 5')
    for name, schedule in [('control', control), ('corrected', treated)]:
        torch.manual_seed(601287)
        report[name] = train(data, schedule.reshape(600, 128), args.base, args.output / name)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
