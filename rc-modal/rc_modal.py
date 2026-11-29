"""Parallel Reality Check generation and training with immutable Volume outputs."""
from pathlib import Path
import json
import asyncio
import os
import time
import uuid
from hashlib import sha256

import modal
from rcgen.job_limits import (
    RENDER_TIMEOUT_S, RENDER_RETRIES, COORDINATOR_TIMEOUT_S,
    reserve_wave_budget, prepare_render_retry, commit_metadata,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACK = Path(os.environ.get('RC_PARTICIPANT_PACK', ROOT / '.local/contestant-pack'))
if modal.is_local() and not (PACK / 'PUBLISHED_FROM').is_file():
    raise RuntimeError('Set RC_PARTICIPANT_PACK to the original pinned organiser pack')
VOLUME = os.environ.get('RC_LABEL_OUTPUT_VOLUME', 'rc-data')
APP_NAME = os.environ.get('RC_LABEL_APP_NAME', 'rc-modular-label-future')
app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME)
sim_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libegl1', 'libgl1', 'libglx-mesa0', 'libgl1-mesa-dri', 'libosmesa6')
    .pip_install_from_requirements(str(HERE / 'engine-requirements.txt'))
    .pip_install('opencv-python-headless==4.13.0.92')
    .env({'RC_LABEL_OUTPUT_VOLUME': VOLUME, 'RC_LABEL_APP_NAME': APP_NAME,
          'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa',
          'PYTHONPATH': '/app:/engine', 'RC_ENGINE_DIR': '/engine',
          'PYTHONDONTWRITEBYTECODE': '1', 'RC_RENDER_OFFSAMPLES': '0'})
    .add_local_dir(PACK / 'engine', '/engine', ignore=['.venv', '__pycache__'])
    .add_local_file(PACK / 'PUBLISHED_FROM', '/PUBLISHED_FROM')
    .add_local_dir(ROOT / 'data_pipeline', '/app/data_pipeline', ignore=['__pycache__'])
    .add_local_dir(ROOT / 'configs', '/app/configs')
    .add_local_dir(ROOT / 'training/modular_perception', '/app/training/modular_perception', ignore=['__pycache__'])
    .add_local_dir(HERE / 'packs-ours', '/app/packs-ours')
    .add_local_dir(HERE / 'rcgen', '/app/rcgen', ignore=['__pycache__'])
)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


@app.function(image=sim_image, cpu=2, memory=4096, volumes={'/data': vol},
              timeout=600, max_containers=500, retries=0, scaledown_window=2)
def smoke(task_id: str = 'ours_tray_b16', seed: int = 100000):
    from rcgen.render import render_episodes
    from rc_engine.tasks import builtin_catalog
    from rc_engine.packs import load_packs
    started = time.monotonic()
    catalog = builtin_catalog()
    tasks = load_packs('/app/packs-ours', catalog)
    directory = f'/data/pilots/{uuid.uuid4().hex}/{task_id}'
    render_episodes(task_id, [seed], 'eval', directory, '/app/packs-ours')
    result = {'tasks_validated': len(tasks), 'task': task_id,
              'seed': seed, 'output': directory, 'seconds': time.monotonic() - started,
              'files': sorted(p.name for p in Path(directory).iterdir())}
    save_json(Path(directory) / 'metrics.json', result)
    vol.commit()
    return result


@app.function(image=sim_image, cpu=2, memory=4096, volumes={'/data': vol},
              timeout=RENDER_TIMEOUT_S, max_containers=500, retries=RENDER_RETRIES, scaledown_window=2)
def render_shard(task_id: str, seed0: int, n: int, profile: str, run_id: str,
                 packdir: str = '/app/configs/modular_coverage/packs/coverage'):
    from data_pipeline.modular_perception import render_shard as capture
    directory = Path(f'/data/frames/{run_id}/{profile}/{task_id}/{seed0:07d}')
    vol.reload()
    existing = directory / 'manifest.json'
    owner = None
    if existing.exists():
        result = json.loads(existing.read_text())
        if result['seeds'] != list(range(seed0, seed0 + n)) or result['profile'] != profile:
            raise ValueError('Existing immutable shard conflicts with requested inputs')
    else:
        call_id = modal.current_function_call_id()
        owner = prepare_render_retry(directory, call_id,
            Path('/data/frames') / run_id / '_quarantine' / call_id / task_id)
        vol.commit()
        coverage = json.loads(Path('/app/configs/modular_coverage/manifest.json').read_text())
        item = next(t for t in coverage['tasks'] if t['task_id'] == task_id)
        split = 'train' if item['v1_split'] == 'train' else 'val'
        result = capture(task_id, range(seed0, seed0 + n), profile, packdir, directory,
                         split=split, heldout_rooms=('office',))
        vol.commit()
    from data_pipeline.modular_perception.eligibility import audit_shard
    audit = audit_shard(directory)
    if owner is not None:
        owner.unlink(missing_ok=True)
    vol.commit()
    return dict(audit, task=task_id, seed0=seed0, output=str(directory),
                elapsed_s=result['elapsed_s'], label_writer_sha256=result['label_writer_sha256'],
                participant_revision=result['participant_revision'])


async def publish_progress(results, run_id, failures, *, phase):
    from data_pipeline.modular_perception.eligibility import make_allowlist
    output = Path('/data/frames') / run_id
    report = make_allowlist(results, run_id)
    report.update(failures=failures, completed_shards=len(results), phase=phase,
                  updated_at=time.time())
    save_json(output / 'progress.json', report)
    if report['eligible'] and not (output / 'production_approval.json').exists():
        writers = {r['label_writer_sha256'] for r in results}
        revisions = {r['participant_revision'] for r in results}
        if writers != {'88bca495bb5c63815d0932ea5275ac85b7bea18cefd7f6395cc52392c2f19b6a'} or revisions != {'60b22acaa2deda6b93b18d8af04e178f62a7c561'}:
            raise ValueError('Label writer or participant differs from certified pilot')
        save_json(output / 'eligible-10k.json', report)
        save_json(output / 'production_approval.json', dict(report,
            schema='modular-production-approval-v1', status='APPROVED',
            production_run_id=run_id, run_root=str(output),
            label_writer_sha256=next(iter(writers)), participant_revision=next(iter(revisions))))
    await commit_metadata(vol.commit.aio)
    print(json.dumps({k: report[k] for k in ('completed_shards', 'images', 'counts', 'eligible', 'phase', 'failures')}), flush=True)
    return report


@app.function(image=sim_image, cpu=2, memory=4096, volumes={'/data': vol},
              timeout=900, max_containers=50, retries=0, scaledown_window=2)
def audit_existing(job):
    from data_pipeline.modular_perception.eligibility import audit_shard
    task, seed0, n, profile, run_id, packdir = job
    directory = Path(f'/data/frames/{run_id}/{profile}/{task}/{seed0:07d}')
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['seeds'] != list(range(seed0, seed0 + n)) or manifest['profile'] != profile:
        raise ValueError('Committed shard does not match original job')
    audit = audit_shard(directory)
    return dict(audit, task=task, seed0=seed0, output=str(directory),
                elapsed_s=manifest['elapsed_s'], label_writer_sha256=manifest['label_writer_sha256'],
                participant_revision=manifest['participant_revision'])


@app.function(image=sim_image, cpu=1, memory=2048, volumes={'/data': vol},
              timeout=COORDINATOR_TIMEOUT_S, max_containers=1, retries=0, scaledown_window=2)
async def recover_wave(jobs, run_id, recovery_id, reuse_results=None):
    """Deploy first, then spawn this call. Completed immutable shards are never rendered."""
    from data_pipeline.modular_perception.eligibility import validate_run_id
    validate_run_id(run_id)
    await vol.reload.aio()
    output = Path('/data/frames') / run_id
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'recovery-active.lock'
    recovery = output / 'recoveries' / recovery_id
    results, failures, existing, missing = [], [], [], []
    reusable = {r['output']: r for r in (reuse_results or [])}
    expected = {str(output / j[3] / j[0] / f'{j[1]:07d}') for j in jobs}
    if not set(reusable).issubset(expected):
        raise ValueError('Reusable audit receipt is outside original jobs')
    lock.mkdir()  # independent of client lifetime; concurrent recoveries fail closed
    try:
        recovery.mkdir(parents=True, exist_ok=False)
        for job in jobs:
            task, seed0, n, profile, job_run, _ = job
            if job_run != run_id:
                raise ValueError('Cross-run recovery rejected')
            directory = output / profile / task / f'{seed0:07d}'
            if (directory / 'manifest.json').is_file():
                prior = reusable.get(str(directory))
                if prior is not None:
                    manifest_hash = sha256((directory / 'manifest.json').read_bytes()).hexdigest()
                    if manifest_hash != prior['manifest_sha256']:
                        raise ValueError(f'Previously audited immutable manifest changed: {directory}')
                    results.append(prior)
                else:
                    existing.append(job)
            else:
                missing.append(job)
                # Original app is confirmed stopped. Preserve partial bytes for audit;
                # move stale locks/partials aside before resubmitting only missing seeds.
                candidates = [directory, Path(str(directory) + '.lock'),
                              directory.parent / f'.{directory.name}.render-call']
                candidates += list(directory.parent.glob(f'.{seed0:07d}.partial-*')) if directory.parent.exists() else []
                for candidate in candidates:
                    if candidate.exists():
                        quarantine = output / '_quarantine' / recovery_id / task / candidate.name
                        quarantine.parent.mkdir(parents=True, exist_ok=True)
                        candidate.rename(quarantine)
        save_json(recovery / 'inventory.json', dict(existing_jobs=existing, missing_jobs=missing,
            committed_shards=len(existing) + len(results), reused_shards=len(results),
            missing_shards=len(missing), total_shards=len(jobs),
            recovery_id=recovery_id, original_run_id=run_id, initial_at=time.time()))
        await commit_metadata(vol.commit.aio)
        print(json.dumps(dict(inventory_existing=len(existing), reused_receipts=len(results), inventory_missing=len(missing))), flush=True)
        if results:
            await publish_progress(results, run_id, failures, phase='reusing-certified-receipts')
        async def invoke(function, args):
            call = await function.spawn.aio(*args)
            return await call.get.aio()
        pending = [asyncio.create_task(invoke(audit_existing, (job,))) for job in existing]
        for completed, future in enumerate(asyncio.as_completed(pending), 1):
            try:
                results.append(await future)
            except Exception as exc:
                failures.append(repr(exc))
            if completed % 10 == 0 or completed == len(pending):
                await publish_progress(results, run_id, failures, phase='auditing-committed')
        if failures:
            raise RuntimeError('Committed shard audit failed; missing renders not launched')
        save_json(recovery / 'audited-inventory.json', dict(results=results, missing_jobs=missing))
        await commit_metadata(vol.commit.aio)
        render_slots = asyncio.Semaphore(3)
        async def render_missing(job):
            async with render_slots:
                return await invoke(render_shard, tuple(job))
        pending = [asyncio.create_task(render_missing(job)) for job in missing]
        for completed, future in enumerate(asyncio.as_completed(pending), 1):
            try:
                results.append(await future)
            except Exception as exc:
                failures.append(repr(exc))
            if completed % 10 == 0 or completed == len(pending):
                await publish_progress(results, run_id, failures, phase='recovering-missing')
        report = await publish_progress(results, run_id, failures, phase='complete')
        save_json(output / 'final.json', report)
        if failures:
            raise RuntimeError(f'{len(failures)} missing shards failed')
        return dict(images=report['images'], counts=report['counts'], completed_shards=len(results))
    finally:
        lock.rmdir()
        await commit_metadata(vol.commit.aio)


@app.local_entrypoint()
def render(tasks_file: str = 'tasks.txt', variation: str = 'eval', seeds_per_shard: int = 25,
           shards_per_task: int = 7, seed_base: int = 100000, run_id: str = '',
           packdir: str = '/app/configs/modular_coverage/packs/coverage', task_limit: int = 0,
           reserved_budget_usd: float = 0.0):
    from data_pipeline.modular_perception.eligibility import validate_run_id
    path = Path(tasks_file)
    if not path.exists():
        path = HERE / tasks_file
    tasks = [t.strip() for t in path.read_text().splitlines() if t.strip()]
    if task_limit:
        tasks = tasks[:task_limit]
    if not 1 <= seeds_per_shard <= 50 or not 1 <= shards_per_task <= 7:
        raise ValueError('Use 1–50 seeds per shard, 1–7 shards per task')
    if len(tasks) != len(set(tasks)) or len(tasks) > 71:
        raise ValueError('Tasks must be unique and at most 71')
    run_id = run_id or time.strftime('labels-corrected-%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:6]
    validate_run_id(run_id)
    jobs = [(task, seed_base + 10000 * index + shard * seeds_per_shard,
             seeds_per_shard, variation, run_id, packdir)
            for index, task in enumerate(tasks) for shard in range(shards_per_task)]
    if any(900000 <= seed < 900200 for _, seed0, n, *_ in jobs for seed in range(seed0, seed0 + n)):
        raise ValueError('Reserved test seeds are excluded from this training wave')
    reservation = reserve_wave_budget(ROOT / '.local/modular-v2/a-budget-ledger.json',
                                      run_id, len(jobs), reserved_budget_usd)
    output = ROOT / '.local/modular-v2' / run_id
    output.mkdir(parents=True, exist_ok=False)
    launch = {'run_id': run_id, 'jobs': len(jobs), 'task_count': len(tasks),
        'parents': len(jobs) * seeds_per_shard, 'expected_images': len(jobs) * seeds_per_shard * 6,
        'max_containers': 500, 'cpu_per_worker': 2, **reservation,
        'additional_ceiling_usd': 100,
        'volume': VOLUME, 'packdir': packdir, 'profile': variation,
        'shard_jobs': jobs, 'code_revision': os.environ.get('RC_CODE_REVISION', 'uncommitted')}
    save_json(output / 'launch.json', launch)
    function = modal.Function.from_name(APP_NAME, 'recover_wave')
    call = function.spawn(jobs, run_id, time.strftime('recovery-%Y%m%dT%H%M%S'))
    save_json(output / 'durable-call.json', {'function_call_id': call.object_id})
    print(call.object_id, flush=True)
