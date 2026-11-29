"""Audited fresh ACT launcher; print a plan by default and execute only with --run."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import time


def build_plan(dataset, output, batch_per_rank=8, workers=8, steps=30000, world_size=2, *, fixture=False):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    conversion = json.loads((dataset.parent / 'conversion.json').read_text())
    if conversion.get('test_fixture') and not fixture:
        raise ValueError('Fixture-only datasets require explicit --test-fixture and cannot enter real training')
    if dataset.name != 'train' or conversion['partitions']['train']['root'] != str(dataset):
        raise ValueError('Train root must be the audited conversion train partition')
    if world_size != 2 or batch_per_rank < 1 or workers < 1 or steps < 1:
        raise ValueError('ACT recipe requires two ranks and positive batch/workers/steps')
    info = json.loads((dataset / 'meta/info.json').read_text())
    if info.get('codebase_version') != 'v3.0' or info.get('fps') != 20:
        raise ValueError('Only 20Hz LeRobot v3 data is supported')
    if info['total_frames'] < 1:
        raise ValueError('No training frames')
    global_batch = batch_per_rank * world_size
    epoch_steps = math.ceil(math.ceil(info['total_frames'] / batch_per_rank) / world_size)
    cli = shutil.which('lerobot-train') or 'lerobot-train'
    command = [shutil.which('torchrun') or 'torchrun', '--standalone', '--nnodes=1', '--nproc-per-node=2', cli,
               f'--dataset.repo_id={conversion["partitions"]["train"]["repo_id"]}',
               f'--dataset.root={dataset}', '--dataset.eval_split=0', '--policy.type=act',
               '--policy.device=cuda', '--policy.push_to_hub=false', '--policy.pretrained_backbone_weights=null',
               '--policy.chunk_size=32', '--policy.n_action_steps=16', '--accelerator.mixed_precision=bf16',
               f'--batch_size={batch_per_rank}', f'--num_workers={workers}', '--prefetch_factor=2',
               f'--steps={steps}', f'--save_freq={epoch_steps}', f'--log_freq={epoch_steps}',
               '--env_eval_freq=0', '--eval_steps=0', '--trackio.enable=false',
               f'--output_dir={output}', '--job_name=rc-fresh-act-v2', '--seed=20261129']
    return {'schema_version': 'rc-act-plan-v1', 'dataset_root': str(dataset), 'output_dir': str(output),
            'conversion_sha256': hashlib.sha256((dataset.parent / 'conversion.json').read_bytes()).hexdigest(),
            'train_manifest_sha256': conversion['partitions']['train']['manifest_sha256'],
            'test_fixture': bool(conversion.get('test_fixture')), 'global_batch': global_batch,
            'batch_per_rank': batch_per_rank, 'workers_per_rank': workers, 'cpu_reservation_minimum': 16,
            'epoch_steps': epoch_steps, 'train_frames': info['total_frames'], 'steps': steps,
            'command': command, 'training_from_scratch': True,
            'notes': ['ACT conditions on six current+goal views; instruction retained as task metadata, not consumed by ACT.',
                      'Checkpoints and logged training metrics every complete global dataloader epoch.',
                      'Held-out roots remain separate for the paired evaluator; no automatic random eval split.',
                      'Batch is conservative; parent must measure bounded smoke/probes before increasing.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-per-rank', type=int, default=8)
    p.add_argument('--workers-per-rank', type=int, default=8)
    p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--run', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Bound process to 120s and at most 20 steps')
    p.add_argument('--resume-config', type=Path)
    p.add_argument('--test-fixture', action='store_true')
    a = p.parse_args()
    plan = build_plan(a.dataset, a.output, a.batch_per_rank, a.workers_per_rank,
                      min(a.steps, 20) if a.smoke else a.steps, fixture=a.test_fixture)
    if a.resume_config:
        checkpoint = a.resume_config.resolve()
        if not checkpoint.is_relative_to(a.output.resolve() / 'checkpoints'):
            raise ValueError('Resume must point inside this fresh run checkpoint directory')
        saved = json.loads(checkpoint.read_text())
        prior = json.loads(a.output.with_suffix('.launch.json').read_text())
        for key in ('conversion_sha256', 'train_manifest_sha256', 'global_batch'):
            if prior[key] != plan[key]:
                raise ValueError(f'Resume lineage changed: {key}')
        if Path(saved['dataset']['root']).resolve() != a.dataset.resolve() or saved['policy']['type'] != 'act':
            raise ValueError('Resume config points at an unrelated dataset or policy')
        plan['command'] = plan['command'][:5] + [f'--config_path={checkpoint}', '--resume=true']
        plan['training_from_scratch'] = False
    print(json.dumps(plan, indent=2), flush=True)
    print(shlex.join(plan['command']), flush=True)
    if not a.run:
        return
    from .runtime_probe import probe
    plan['runtime'] = probe(require_gpu=True)
    plan['started_at_unix'] = time.time()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.with_suffix('.launch.json').write_text(json.dumps(plan, indent=2) + '\n')
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    log = a.output.with_suffix('.train.log')
    with log.open('a') as stream:
        process = subprocess.Popen(plan['command'], env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=120 if a.smoke else None)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            returncode = 124
    result = {'returncode': returncode, 'elapsed_s': time.time() - plan['started_at_unix'],
              'log': str(log), 'smoke': a.smoke}
    a.output.with_suffix('.result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    if returncode:
        raise SystemExit(returncode)

if __name__ == '__main__':
    main()
