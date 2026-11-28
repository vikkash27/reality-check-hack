"""Run declared development probes; never reads or evaluates a sealed panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CANON = Path('/Users/vikkash/.t3/projects/reality-check-hack/.local/scale-fit-v1')
STUDENT = Path('/Users/vikkash/.t3/worktrees/reality-check-hack/t3-7a7432ad-b422a8d84079e555/training/scale_public_fit/model.py')
PANELS = dict(development=(25161000, 25161001, 25161016, 25161017),
              fresh=(25161100, 25161101, 25161116, 25161117))


def run(panel, workers):
    seeds = PANELS[panel]
    fit = CANON / 'fit-300'
    parents = json.loads((fit / 'fit.json').read_text())['parents']
    if set(seeds) & set(parents):
        raise ValueError('Development probe overlaps a training parent')
    baseline = json.loads((CANON / 'development-300/freeze.json').read_text())
    hashes = {k: hashlib.sha256((fit / (k+'.npz')).read_bytes()).hexdigest() for k in ('flux', 'rgb', 'state')}
    if hashes != baseline['models']:
        raise ValueError('Frozen 300 model changed')
    identity = dict(input_commit='81ca49d9e4cb5c2bba4afc3a88d08440f28f6709',
                    original_freeze=baseline, panel=panel, seeds=seeds,
                    student_module_sha256=hashlib.sha256(STUDENT.read_bytes()).hexdigest(),
                    teacher_sources={str(p.relative_to('/tmp/rc-grey-kit-export')): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(Path('/tmp/rc-grey-kit-export').rglob('*.py'))},
                    adapter_sha256=hashlib.sha256((ROOT/'mixer.py').read_bytes()).hexdigest())
    dest = ROOT / 'evidence' / panel
    dest.mkdir(exist_ok=True, parents=True)
    freeze = dest / 'freeze.json'
    serialized = json.dumps(identity, indent=2) + '\n'
    if freeze.exists() and freeze.read_text() != serialized:
        raise ValueError('Existing probe freeze changed')
    freeze.write_text(serialized)
    jobs = []
    for i, seed in enumerate(seeds):
        variants = [('flux', False)] if panel == 'development' else [
            ('shadow', False), ('zero', False), ('zero', True), ('flux', False), ('flux', True)]
        for arm, repair in variants:
            name = f'{seed}-{arm}-' + ('reconciled' if repair else 'original')
            output = dest / (name + '.json')
            if output.exists():
                continue
            argv = [sys.executable, '-m', 'evaluation.challengers.scale_baseline_repair.diagnose',
                    '--source', '/tmp/rc-grey-kit-export', '--loader', str(CANON/'src/data_pipeline'),
                    '--seed', str(seed), '--index', str(i), '--out', str(output),
                    '--mix', arm, '--weights', str(fit), '--student-module', str(STUDENT)]
            if repair:
                argv.append('--reconcile')
            if panel == 'development':
                argv.extend(['--prior', str(CANON / f'development-300/{seed}-flux.json')])
            jobs.append(argv)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda cmd: subprocess.run(cmd, check=True), jobs))
    rows = [json.loads(p.read_text()) for p in sorted(dest.glob('*.json')) if p.name != 'freeze.json']
    for seed in seeds:
        group = [r for r in rows if r['case']['seed'] == seed]
        if len({r['initial_hash'] for r in group}) != 1 or len({json.dumps(r['reset_camera_sha256'],sort_keys=True) for r in group}) != 1:
            raise ValueError('Reset parity failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=tuple(PANELS))
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    run(a.panel, a.workers)
