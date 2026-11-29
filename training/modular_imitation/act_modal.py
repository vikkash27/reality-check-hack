"""Run an isolated, bounded G2 ACT job on two H100s via Modal."""

from collections import deque
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from threading import Timer
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/g2')
IMAGE = ('ghcr.io/lucasucal/rc-policy@'
         'sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4')
BACKBONE = Path(os.environ.get(
    'RC_ACT_BACKBONE_FILE', str(Path.home() / '.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')))
COVERAGE = ROOT / 'configs/modular_coverage/manifest.json' if modal.is_local() else ROOT / 'coverage-manifest.json'
SMOKE = Path(os.environ.get('RC_ACT_SMOKE_DATA', '/private/tmp/rc-g2-smoke-data'))
INPUT_VOLUME = os.environ.get('RC_ACT_INPUT_VOLUME', 'rc-data')
OUTPUT_VOLUME = os.environ.get('RC_ACT_OUTPUT_VOLUME', 'rc-data')
SOURCE_REVISION = os.environ.get('RC_ACT_SOURCE_REVISION', '')
TRAIN_GPU = os.environ.get('RC_ACT_PRODUCTION_GPU', 'H100')
GPU_PRICES = {'H100': 3.95, 'L4': .80, 'A10': 1.10}
if TRAIN_GPU not in GPU_PRICES:
    raise ValueError('RC_ACT_PRODUCTION_GPU must be H100, L4 or A10')
SMOKE_GPUS = 2
TRAIN_GPUS = 1
CPUS = 16
MEMORY_GIB = 64
SMOKE_TIMEOUT = 120
MODAL_SMOKE_TIMEOUT = 360
TRAIN_TIMEOUT = 5700
MODAL_TRAIN_TIMEOUT = 21600
STARTUP_TIMEOUT = 600
EXPECTED_WEIGHT_SHA = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'

def hourly_usd(gpus, gpu_type='H100'):
    return gpus * GPU_PRICES[gpu_type] + CPUS * .0473 + MEMORY_GIB * .008


app = modal.App('rc-g2-goal-act')
artifacts = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=False)
dataset_volume = modal.Volume.from_name(INPUT_VOLUME, create_if_missing=False)
image = (
    modal.Image.from_registry(IMAGE, setup_dockerfile_commands=['USER root', 'ENTRYPOINT []'])
    .env({'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
          'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1',
          'PYTHONPATH': '/g2', 'RC_ACT_BACKBONE': '/g2/backbone', 'HF_HOME': '/tmp/g2-hf',
          'PATH': '/opt/venv/bin:/usr/local/bin:/usr/bin:/bin',
          'GLOO_SOCKET_IFNAME': 'lo', 'NCCL_SOCKET_IFNAME': 'lo',
          'RC_ACT_INPUT_VOLUME': INPUT_VOLUME, 'RC_ACT_OUTPUT_VOLUME': OUTPUT_VOLUME,
          'RC_ACT_SOURCE_REVISION': SOURCE_REVISION, 'RC_ACT_PRODUCTION_GPU': TRAIN_GPU})
)
if modal.is_local():
    image = (image.add_local_dir(ROOT / 'policy', '/g2/policy', ignore=['__pycache__'])
             .add_local_dir(ROOT / 'training/modular_imitation', '/g2/training/modular_imitation', ignore=['__pycache__'])
             .add_local_file(BACKBONE, '/g2/backbone/resnet18-f37072fd.pth')
             .add_local_file(COVERAGE, '/g2/coverage-manifest.json'))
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


def checkpoint_directory(output):
    checkpoints = output / 'checkpoints'
    # LeRobot's completion marker is a relative symlink. Read its destination
    # name and rebuild the mounted path instead of following it via realpath.
    pointer = checkpoints / 'last'
    try:
        label = pointer.readlink().name
    except OSError:
        raise FileNotFoundError(f'No complete ACT checkpoint pointer in {checkpoints}') from None
    if not label.isascii() or not label.isdigit():
        raise ValueError(f'Unexpected ACT checkpoint name: {label!r}')
    step = checkpoints / label
    expected = (
        'pretrained_model/config.json', 'pretrained_model/train_config.json',
        'pretrained_model/model.safetensors', 'training_state/training_step.json',
        'training_state/optimizer_state.safetensors', 'training_state/rng_state.safetensors',
    )
    if not all((step / name).is_file() for name in expected):
        raise FileNotFoundError(f'Incomplete ACT checkpoint in {step}')
    return step


def launch_command(dataset, repo, output, steps, batch, workers, save_freq, *, resume=None, smoke=False):
    module = 'training.modular_imitation.goal_act_cli'
    command = ['/opt/venv/bin/python', '-m']
    if smoke:
        command += ['torch.distributed.run', '--nnodes=1', f'--nproc-per-node={SMOKE_GPUS}',
                    '--node-rank=0', '--master-addr=127.0.0.1', '--master-port=29500', '--module']
    command.append(module)
    if resume is not None:
        return command + [f'--config_path={resume}', '--resume=true', f'--steps={steps}',
                          f'--output_dir={output}']
    return command + [
        f'--dataset.repo_id={repo}', f'--dataset.root={dataset}', '--dataset.eval_split=0',
        '--dataset.video_backend=pyav',
        '--policy.type=goal_act', '--policy.device=cuda', '--policy.push_to_hub=false',
        '--policy.initialize_imagenet_backbone=true', '--accelerator.mixed_precision=bf16',
        '--accelerator.ddp.find_unused_parameters=false',
        f'--batch_size={batch}', f'--num_workers={workers}', '--prefetch_factor=2',
        f'--steps={steps}', f'--save_freq={save_freq}', f'--log_freq={1 if smoke else min(100, save_freq)}',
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
    certificate_path = dataset.parent / 'READY.json'
    certificate = json.loads(certificate_path.read_text())
    if (certificate.get('status') != 'READY'
            or certificate['files_sha256'].get('conversion.json') != manifest_sha):
        raise ValueError('F READY certificate does not admit the requested conversion')
    conversion_path = dataset.parent / 'conversion.json'
    if sha256(conversion_path) != manifest_sha:
        raise ValueError('F immutable conversion digest did not match the launch receipt')
    conversion = json.loads(conversion_path.read_text())
    if conversion.get('test_fixture') is not False or conversion.get('smoke_only'):
        raise ValueError('A test fixture or smoke dataset cannot be used for production')
    if conversion.get('reload_verified') is not True:
        raise ValueError('F must verify an actual LeRobot reload before production')
    if conversion.get('action_semantics') != ACTION_SEMANTICS:
        raise ValueError('F snapshot command labels differ from the ACT target convention')
    part = conversion['partitions']['train']
    if info['total_episodes'] != part['episodes'] or info['total_frames'] != part['frames']:
        raise ValueError('Train partition counts differ from F conversion')
    if part['episodes'] < min_episodes:
        raise ValueError(f'Need at least {min_episodes} certified training episodes')
    declared = conversion['partitions']
    coverage = json.loads(COVERAGE.read_text())
    reserved = set(coverage['reserved_seeds'])
    heldout = {item['task_id'] for item in coverage['tasks'] if item['v1_split'] == 'held_out'}
    withheld_rooms = set(coverage['held_out_rooms'])
    parents, seeds = set(), set()
    for name in ('train', 'val', 'test'):
        if name not in declared:
            continue
        partition = declared[name]
        episodes = dataset.parent / name / 'provenance/episodes.json'
        if (sha256(episodes) != partition['manifest_sha256']
                or certificate['files_sha256'].get(f'{name}/provenance/episodes.json') != partition['manifest_sha256']):
            raise ValueError(f'{name} episode provenance hash did not match the F conversion')
        entries = json.loads(episodes.read_text())
        part_parents = {entry['parent_id'] for entry in entries}
        part_seeds = {entry['seed'] for entry in entries if type(entry.get('seed')) is int}
        if len(entries) != partition['episodes'] or len(entries) != len(part_parents):
            raise ValueError(f'{name} count or parent identity differs from the conversion')
        if any(entry.get('split') != name for entry in entries):
            raise ValueError(f'{name} contains episodes declared in another split')
        if name == 'train':
            if reserved & part_seeds or any(entry['task_id'] in heldout for entry in entries):
                raise ValueError('F train partition overlaps a reserved seed or held-out task')
            sim = [entry for entry in entries if entry.get('source') == 'simulator_teacher']
            sim_seeds = {entry.get('seed') for entry in sim}
            if len(sim_seeds) != len(sim) or any(type(seed) is not int for seed in sim_seeds):
                raise ValueError('Every simulator training parent must have a unique integer seed')
            if any(entry.get('room_id') in withheld_rooms for entry in sim):
                raise ValueError('F train partition contains a held-out room')
        if parents & part_parents or seeds & part_seeds:
            raise ValueError(f'{name} overlaps previously read F parents or simulator seeds')
        parents.update(part_parents)
        seeds.update(part_seeds)
    provenance = {**part, 'certificate_sha256': sha256(certificate_path),
                  'certificate_input_sha256': certificate['input_sha256']}
    return part['repo_id'], info, provenance


def train_once(run_id, code_rev, dataset, manifest_sha, min_episodes, steps, batch, workers, *,
               smoke, resume_run=''):
    from training.modular_imitation.runtime_probe import probe

    started = time.monotonic()
    gpus = SMOKE_GPUS if smoke else TRAIN_GPUS
    gpu_type = 'H100' if smoke else TRAIN_GPU
    rate = hourly_usd(gpus, gpu_type)
    timeout = SMOKE_TIMEOUT if smoke else TRAIN_TIMEOUT
    reservation = (MODAL_SMOKE_TIMEOUT if smoke else TRAIN_TIMEOUT) + STARTUP_TIMEOUT
    dataset = Path(os.path.abspath(dataset))
    if not smoke and (not dataset.is_relative_to(DATASET_MOUNT) or dataset.name != 'train'):
        raise ValueError('Pick the immutable F train partition on the configured dataset Volume')
    repo, info, provenance = train_input(dataset, manifest_sha, min_episodes, smoke=smoke)
    if sha256(Path(os.environ['RC_ACT_BACKBONE']) / 'resnet18-f37072fd.pth') != EXPECTED_WEIGHT_SHA:
        raise ValueError('Staged offline backbone checksum mismatch')
    run = workspace_job(run_id)
    run.mkdir(parents=True, exist_ok=False)
    output = run / 'fit'
    log = run / 'train.log'
    epoch_steps = (info['total_frames'] + batch * gpus - 1) // (batch * gpus)
    frequency = 2 if smoke else min(epoch_steps, 1000)
    resume_checkpoint = None
    if resume_run:
        prior = workspace_job(resume_run)
        receipt = json.loads((prior / 'launch.json').read_text())
        required = {'code_revision': code_rev, 'dataset_sha256': manifest_sha,
                    'global_batch': batch * gpus, 'gpu_count': gpus,
                    'workers_per_rank': workers, 'smoke_only': False}
        if any(receipt[name] != value for name, value in required.items()):
            raise ValueError('Resume requires the same production code, dataset and data-loader topology')
        resume_checkpoint = checkpoint_directory(prior / 'fit') / 'pretrained_model/train_config.json'
        if int(resume_checkpoint.parents[1].name) >= steps:
            raise ValueError('Resume must advance beyond the saved optimizer step')
    command = launch_command(dataset, repo, output, steps, batch, workers, frequency, resume=resume_checkpoint, smoke=smoke)
    record = {'run_id': run_id, 'code_revision': code_rev, 'runtime': probe(require_gpu=True, minimum_gpu_devices=gpus),
              'image': IMAGE, 'dataset_sha256': manifest_sha, 'dataset_provenance': provenance,
              'dataset_root': str(dataset), 'input_volume': INPUT_VOLUME, 'dataset_info': info,
              'global_batch': batch * gpus, 'workers_per_rank': workers, 'planned_steps': steps,
              'checkpoint_every_steps': frequency, 'command': command, 'smoke_only': smoke,
              'output_volume': OUTPUT_VOLUME, 'run_path': str(run), 'gpu_count': gpus, 'modal_gpu_selector': gpu_type, 'gpu_hourly_usd': rate,
              'max_function_usd': reservation * rate / 3600,
              'started_unix': time.time(), 'backbone_sha256': EXPECTED_WEIGHT_SHA,
              'parent_resume_checkpoint': str(resume_checkpoint) if resume_checkpoint else None}
    save(run / 'launch.json', record)
    artifacts.commit()
    last_checkpoint = None

    def persist_checkpoints():
        nonlocal last_checkpoint
        try:
            completed = checkpoint_directory(output)
        except FileNotFoundError:
            return
        if completed != last_checkpoint:
            last_checkpoint = completed
            save(run / 'latest-checkpoint.json', {'step': int(completed.name), 'path': str(completed)})
            artifacts.commit()

    try:
        fit_started = time.monotonic()
        deadline = (fit_started if smoke else started) + timeout
        timed_out = False
        try:
            buffer = 0 if smoke else 240
            on_tick = (lambda: None) if smoke else persist_checkpoints
            first = run_process(command, log, deadline - time.monotonic() - buffer, on_tick)
        except TimeoutError:
            if smoke or last_checkpoint is None:
                raise
            timed_out = True
            first = round(time.monotonic() - fit_started, 2)
        if smoke:
            checkpoint = checkpoint_directory(output) / 'pretrained_model/train_config.json'
            next_command = launch_command(dataset, repo, output, steps + 1, batch, workers, frequency,
                                          resume=checkpoint, smoke=True)
            resume = run_process(next_command, log, deadline - time.monotonic())
        else:
            resume = None
        from training.modular_imitation.act_export import export_checkpoint, validate_partition
        deployed = export_checkpoint(checkpoint_directory(output) / 'pretrained_model', run / 'weights', record)
        val = dataset.parent / 'val'
        validation = (validate_partition(run / 'weights', val, device='cuda', max_windows=8 if smoke else 32)
                      if (val / 'meta/info.json').is_file() else None)
        elapsed = time.monotonic() - started
        fit_steps = int(deployed['checkpoint'])
        original_step = int(resume_checkpoint.parents[1].name) if resume_checkpoint else 0
        result = {'status': 'partial_checkpoint' if timed_out else 'passed',
                  'fit_seconds': first, 'resume_seconds': resume, 'elapsed_seconds': elapsed,
                  'fit_steps_per_second': (steps if smoke else fit_steps - original_step) / first,
                  'spent_function_estimate_usd': rate * elapsed / 3600,
                  'deployed': deployed, 'frozen_validation': validation}
        save(run / 'result.json', result)
        return result
    except Exception as error:
        save(run / 'failure.json', {'error': str(error), 'elapsed_seconds': time.monotonic() - started})
        raise
    finally:
        if log.is_file():
            with log.open() as stream:
                (run / 'tail-20.log').write_text(''.join(deque(stream, maxlen=20)))
        artifacts.commit()


@app.function(image=smoke_image, gpu=f'H100:{SMOKE_GPUS}', cpu=CPUS, memory=MEMORY_GIB * 1024,
              volumes={'/artifacts': artifacts}, timeout=MODAL_SMOKE_TIMEOUT,
              startup_timeout=STARTUP_TIMEOUT, scaledown_window=2, retries=0, max_containers=1,
              block_network=True)
def smoke(run_id: str, code_rev: str, batch: int = 4, workers: int = 0):
    return train_once(run_id, code_rev, '/g2/smoke/train', None, 0, 2, batch, workers, smoke=True)


def training_budget_exhausted():
    print('G2 ACT hard runtime cap reached. Prior committed checkpoints are durable.', flush=True)
    os._exit(124)


@app.function(image=image, gpu=f'{TRAIN_GPU}:{TRAIN_GPUS}', cpu=CPUS, memory=MEMORY_GIB * 1024, volumes=mounts,
              timeout=MODAL_TRAIN_TIMEOUT, startup_timeout=STARTUP_TIMEOUT, scaledown_window=2,
              retries=0, max_containers=1, single_use_containers=True, block_network=True)
def train(run_id: str, code_rev: str, dataset: str, manifest_sha: str, min_episodes: int,
          steps: int, batch: int, workers: int = 6, resume_run: str = ''):
    if SOURCE_REVISION and code_rev != SOURCE_REVISION:
        raise ValueError('Training launch source does not match the stamped deployment')
    if min_episodes not in (500, 1000, 3000):
        raise ValueError('Launch G2 only on an authorised 500, 1k or 3k F milestone')
    if not 1 <= steps <= 30000 or not 1 <= batch <= 32 or not 1 <= workers <= 8:
        raise ValueError('Invalid G2 training dimensions')
    if re.fullmatch(r'[0-9a-f]{64}', manifest_sha) is None:
        raise ValueError('F immutable manifest SHA-256 must be supplied')
    budget = Timer(TRAIN_TIMEOUT, training_budget_exhausted)
    budget.daemon = True
    budget.start()
    try:
        return train_once(run_id, code_rev, dataset, manifest_sha, min_episodes, steps, batch, workers,
                          smoke=False, resume_run=resume_run)
    finally:
        budget.cancel()


@app.local_entrypoint()
def launch(run_id: str, code_rev: str, dataset: str, manifest_sha: str, min_episodes: int,
           steps: int, batch: int, workers: int = 6, resume_run: str = ''):
    workspace_job(run_id)
    if re.fullmatch(r'[0-9a-f]{40}', code_rev) is None:
        raise ValueError('Pin the complete G2 source commit')
    call = train.spawn(run_id, code_rev, dataset, manifest_sha, min_episodes, steps, batch, workers, resume_run)
    print(json.dumps({'run_id': run_id, 'code_revision': code_rev, 'dataset': dataset,
                      'dataset_sha256': manifest_sha, 'app_id': app.app_id,
                      'function_call_id': call.object_id, 'output_volume': OUTPUT_VOLUME,
                      'output_path': str(workspace_job(run_id)),
                      'reservation_usd': round((TRAIN_TIMEOUT + STARTUP_TIMEOUT) * hourly_usd(TRAIN_GPUS, TRAIN_GPU) / 3600, 2)}))


@app.local_entrypoint()
def launch_smoke(run_id: str, code_rev: str, batch: int = 4):
    workspace_job(run_id)
    if not SMOKE.is_dir():
        raise ValueError('Set RC_ACT_SMOKE_DATA to the two-partition smoke fixture')
    call = smoke.spawn(run_id, code_rev, batch, 0)
    print(json.dumps({'run_id': run_id, 'code_revision': code_rev, 'app_id': app.app_id,
                      'function_call_id': call.object_id, 'volume': OUTPUT_VOLUME,
                      'output_path': str(workspace_job(run_id))}))
