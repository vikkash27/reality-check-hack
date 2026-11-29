"""Run an isolated, bounded G2 ACT job on two H100s via Modal."""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/g2')
IMAGE = ('ghcr.io/lucasucal/rc-policy@'
         'sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4')
BACKBONE = Path(os.environ.get(
    'RC_ACT_BACKBONE_FILE', str(Path.home() / '.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')))
SMOKE = Path(os.environ.get('RC_ACT_SMOKE_DATA', '/private/tmp/rc-g2-smoke-data'))
INPUT_VOLUME = os.environ.get('RC_ACT_INPUT_VOLUME', 'rc-data')
OUTPUT_VOLUME = os.environ.get('RC_ACT_OUTPUT_VOLUME', 'rc-data')
GPU_COUNT = 2
CPUS = 16
MEMORY_GIB = 64
GPU_HOURLY_USD = GPU_COUNT * 3.95 + CPUS * .0473 + MEMORY_GIB * .008
SMOKE_TIMEOUT = 120
TRAIN_TIMEOUT = 5700
STARTUP_TIMEOUT = 600
EXPECTED_WEIGHT_SHA = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'

app = modal.App('rc-g2-goal-act')
artifacts = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=False)
dataset_volume = modal.Volume.from_name(INPUT_VOLUME, create_if_missing=False)
image = (
    modal.Image.from_registry(IMAGE, setup_dockerfile_commands=['USER root', 'ENTRYPOINT []'])
    .env({'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
          'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1',
          'PYTHONPATH': '/g2', 'RC_ACT_BACKBONE': '/g2/backbone', 'HF_HOME': '/tmp/g2-hf',
          'PATH': '/opt/venv/bin:/usr/local/bin:/usr/bin:/bin',
          'RC_ACT_INPUT_VOLUME': INPUT_VOLUME, 'RC_ACT_OUTPUT_VOLUME': OUTPUT_VOLUME})
)
if modal.is_local():
    image = (image.add_local_dir(ROOT / 'policy', '/g2/policy', ignore=['__pycache__'])
             .add_local_dir(ROOT / 'training/modular_imitation', '/g2/training/modular_imitation', ignore=['__pycache__'])
             .add_local_file(BACKBONE, '/g2/backbone/resnet18-f37072fd.pth'))
smoke_image = image.add_local_dir(SMOKE, '/g2/smoke') if modal.is_local() and SMOKE.is_dir() else image
DATASET_MOUNT = '/artifacts' if INPUT_VOLUME == OUTPUT_VOLUME else '/datasets'
mounts = {'/artifacts': artifacts}
if INPUT_VOLUME != OUTPUT_VOLUME:
    mounts[DATASET_MOUNT] = dataset_volume.with_mount_options(read_only=True)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, payload):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def workspace_job(run_id):
    if re.fullmatch(r'g2-[a-z0-9][a-z0-9-]{4,75}', run_id) is None:
        raise ValueError('Use a unique lower-case g2-* run ID')
    return Path('/artifacts/g2-act') / run_id


def launch_command(dataset, repo, output, steps, batch, workers, save_freq, *, resume=None):
    command = ['/opt/venv/bin/python', '-m', 'torch.distributed.run', '--standalone',
               '--nnodes=1', '--nproc-per-node=2', '--module',
               'training.modular_imitation.goal_act_cli']
    if resume is not None:
        return command + [f'--config_path={resume}', '--resume=true', f'--steps={steps}']
    return command + [
        f'--dataset.repo_id={repo}', f'--dataset.root={dataset}', '--dataset.eval_split=0',
        '--policy.type=goal_act', '--policy.device=cuda', '--policy.push_to_hub=false',
        '--policy.initialize_imagenet_backbone=true', '--accelerator.mixed_precision=bf16',
        f'--batch_size={batch}', f'--num_workers={workers}', '--prefetch_factor=2',
        f'--steps={steps}', f'--save_freq={save_freq}', f'--log_freq={min(100, save_freq)}',
        '--env_eval_freq=0', '--eval_steps=0', '--trackio.enable=false',
        f'--output_dir={output}', '--job_name=rc-g2-goal-act', '--seed=20261129',
    ]


def run_process(cmd, log, timeout, on_tick=lambda: None):
    started = time.monotonic()
    with log.open('ab', buffering=0) as sink, log.open('rb', buffering=0) as reader:
        reader.seek(0, 2)
        process = subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if time.monotonic() - started >= timeout:
                    raise TimeoutError(f'ACT subprocess exceeded {timeout}s')
                sys.stdout.write(reader.read().decode(errors='replace'))
                sys.stdout.flush()
                on_tick()
                time.sleep(.5)
            sys.stdout.write(reader.read().decode(errors='replace'))
            sys.stdout.flush()
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return round(time.monotonic() - started, 2)


def train_input(dataset, manifest_sha, min_episodes, *, smoke):
    from policy.backends.configuration_goal_act import ACTION_SEMANTICS, IMAGE_FEATURES
    info = json.loads((dataset / 'meta/info.json').read_text())
    if info.get('codebase_version') != 'v3.0' or info.get('fps') != 20:
        raise ValueError('ACT requires a 20 Hz LeRobot v3 snapshot')
    features = info['features']
    if set(k for k in features if k.startswith('observation.images.')) != set(IMAGE_FEATURES):
        raise ValueError('F snapshot does not contain exactly the pinned current/goal camera schema')
    for key in ('observation.state', 'action'):
        if features[key]['shape'] != [7]:
            raise ValueError(f'Wrong vector width for {key}')
    if smoke:
        marker = json.loads((dataset / 'smoke_source.json').read_text())
        if marker.get('smoke_only') is not True:
            raise ValueError('Smoke requires a plumbing-only sample')
        return marker['repo_id'], info, marker
    conversion_path = dataset.parent / 'conversion.json'
    if sha256(conversion_path) != manifest_sha:
        raise ValueError('F immutable conversion digest did not match the launch receipt')
    conversion = json.loads(conversion_path.read_text())
    if conversion.get('test_fixture') is not False or conversion.get('smoke_only'):
        raise ValueError('A test fixture or smoke dataset cannot be used for production')
    if conversion.get('action_semantics') != ACTION_SEMANTICS:
        raise ValueError('F snapshot command labels differ from the ACT target convention')
    part = conversion['partitions']['train']
    if info['total_episodes'] != part['episodes'] or info['total_frames'] != part['frames']:
        raise ValueError('Train partition counts differ from F conversion')
    if part['episodes'] < min_episodes:
        raise ValueError(f'Need at least {min_episodes} certified training episodes')
    episodes = dataset / 'provenance/episodes.json'
    if sha256(episodes) != part['manifest_sha256']:
        raise ValueError('Episode provenance hash did not match the F conversion')
    return part['repo_id'], info, part


def train_once(run_id, code_rev, dataset, manifest_sha, min_episodes, steps, batch, workers, *, smoke):
    from training.modular_imitation.runtime_probe import probe

    started = time.monotonic()
    timeout = SMOKE_TIMEOUT if smoke else TRAIN_TIMEOUT
    dataset = Path(dataset).resolve()
    if not smoke and (not dataset.is_relative_to(DATASET_MOUNT) or dataset.name != 'train'):
        raise ValueError('Pick the immutable F train partition on the configured dataset Volume')
    repo, info, provenance = train_input(dataset, manifest_sha, min_episodes, smoke=smoke)
    if sha256(Path(os.environ['RC_ACT_BACKBONE']) / 'resnet18-f37072fd.pth') != EXPECTED_WEIGHT_SHA:
        raise ValueError('Staged offline backbone checksum mismatch')
    run = workspace_job(run_id)
    run.mkdir(parents=True, exist_ok=False)
    output = run / 'fit'
    log = run / 'train.log'
    epoch_steps = (info['total_frames'] + batch * GPU_COUNT - 1) // (batch * GPU_COUNT)
    frequency = 2 if smoke else min(epoch_steps, 1000)
    command = launch_command(dataset, repo, output, steps, batch, workers, frequency)
    record = {'run_id': run_id, 'code_revision': code_rev, 'runtime': probe(require_gpu=True),
              'image': IMAGE, 'dataset_sha256': manifest_sha, 'dataset_provenance': provenance,
              'dataset_root': str(dataset), 'input_volume': INPUT_VOLUME, 'dataset_info': info,
              'global_batch': batch * GPU_COUNT, 'workers_per_rank': workers, 'planned_steps': steps,
              'checkpoint_every_steps': frequency, 'command': command, 'smoke_only': smoke,
              'output_volume': OUTPUT_VOLUME, 'run_path': str(run), 'gpu_hourly_usd': GPU_HOURLY_USD,
              'max_function_usd': (timeout + STARTUP_TIMEOUT) * GPU_HOURLY_USD / 3600,
              'started_unix': time.time(), 'backbone_sha256': EXPECTED_WEIGHT_SHA}
    save(run / 'launch.json', record)
    artifacts.commit()
    last_checkpoint = None

    def persist_checkpoints():
        nonlocal last_checkpoint
        pointer = output / 'checkpoints/last'
        if pointer.is_symlink() and (current := pointer.readlink()) != last_checkpoint:
            last_checkpoint = current
            artifacts.commit()

    try:
        first = run_process(command, log, timeout - (time.monotonic() - started) - 10, persist_checkpoints)
        if smoke:
            checkpoint = output / 'checkpoints/last/pretrained_model/train_config.json'
            next_command = launch_command(dataset, repo, output, steps + 1, batch, workers, frequency,
                                          resume=checkpoint.resolve())
            resume = run_process(next_command, log, timeout - (time.monotonic() - started) - 8)
        else:
            resume = None
        from training.modular_imitation.act_export import export_checkpoint, validate_partition
        deployed = export_checkpoint(output / 'checkpoints/last/pretrained_model', run / 'weights', record)
        validation = (validate_partition(run / 'weights', dataset.parent / 'val', device='cuda', max_windows=8)
                      if smoke else None)
        elapsed = time.monotonic() - started
        result = {'status': 'passed', 'fit_seconds': first, 'resume_seconds': resume,
                  'elapsed_seconds': elapsed, 'fit_steps_per_second': steps / first,
                  'spent_function_estimate_usd': GPU_HOURLY_USD * elapsed / 3600,
                  'deployed': deployed, 'holdout_plumbing': validation}
        save(run / 'result.json', result)
        return result
    except Exception as error:
        save(run / 'failure.json', {'error': str(error), 'elapsed_seconds': time.monotonic() - started})
        raise
    finally:
        from collections import deque
        if log.is_file():
            with log.open() as stream:
                (run / 'tail-20.log').write_text(''.join(deque(stream, maxlen=20)))
        artifacts.commit()


@app.function(image=smoke_image, gpu='H100:2', cpu=CPUS, memory=MEMORY_GIB * 1024,
              volumes={'/artifacts': artifacts}, timeout=SMOKE_TIMEOUT + 30,
              startup_timeout=STARTUP_TIMEOUT, scaledown_window=2, retries=0, max_containers=1)
def smoke(run_id: str, code_rev: str, batch: int = 4, workers: int = 2):
    return train_once(run_id, code_rev, '/g2/smoke/train', None, 0, 2, batch, workers, smoke=True)


@app.function(image=image, gpu='H100:2', cpu=CPUS, memory=MEMORY_GIB * 1024, volumes=mounts,
              timeout=TRAIN_TIMEOUT, startup_timeout=STARTUP_TIMEOUT, scaledown_window=2,
              retries=0, max_containers=1)
def train(run_id: str, code_rev: str, dataset: str, manifest_sha: str, min_episodes: int,
          steps: int, batch: int, workers: int = 6):
    if min_episodes not in (1000, 3000):
        raise ValueError('Launch G2 only on an authorised 1k or 3k F milestone')
    if not 1 <= steps <= 30000 or not 1 <= batch <= 32 or not 1 <= workers <= 8:
        raise ValueError('Invalid G2 training dimensions')
    if re.fullmatch(r'[0-9a-f]{64}', manifest_sha) is None:
        raise ValueError('F immutable manifest SHA-256 must be supplied')
    return train_once(run_id, code_rev, dataset, manifest_sha, min_episodes, steps, batch, workers, smoke=False)
