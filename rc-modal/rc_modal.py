"""Parallel Reality Check generation and training with immutable Volume outputs."""
from pathlib import Path
import json
import os
import time
import uuid

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACK = Path(os.environ.get('RC_PARTICIPANT_PACK', ROOT / '.local/contestant-pack'))
if modal.is_local() and not (PACK / 'PUBLISHED_FROM').is_file():
    raise RuntimeError('Set RC_PARTICIPANT_PACK to the original pinned organiser pack')
VOLUME = 'rc-data'
app = modal.App('rc-modular-v2')
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
sim_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libegl1', 'libgl1', 'libglx-mesa0', 'libgl1-mesa-dri', 'libosmesa6')
    .pip_install_from_requirements(str(HERE / 'engine-requirements.txt'))
    .pip_install('opencv-python-headless==4.13.0.92')
    .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa',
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
              timeout=900, max_containers=500, retries=0, scaledown_window=2)
def render_shard(task_id: str, seed0: int, n: int, profile: str, run_id: str,
                 packdir: str = '/app/configs/modular_coverage/packs/coverage'):
    from data_pipeline.modular_perception import render_shard as capture
    directory = Path(f'/data/frames/{run_id}/{profile}/{task_id}/{seed0:07d}')
    existing = directory / 'manifest.json'
    if existing.exists():
        result = json.loads(existing.read_text())
        if result['seeds'] != list(range(seed0, seed0 + n)) or result['profile'] != profile:
            raise ValueError('Existing immutable shard conflicts with requested inputs')
    else:
        coverage = json.loads(Path('/app/configs/modular_coverage/manifest.json').read_text())
        item = next(t for t in coverage['tasks'] if t['task_id'] == task_id)
        split = 'train' if item['v1_split'] == 'train' else 'val'
        result = capture(task_id, range(seed0, seed0 + n), profile, packdir, directory,
                         split=split, heldout_rooms=('office',))
        vol.commit()
    from data_pipeline.modular_perception.eligibility import audit_shard
    audit = audit_shard(directory)
    vol.commit()
    return dict(audit, task=task_id, seed0=seed0, output=str(directory),
                elapsed_s=result['elapsed_s'], label_writer_sha256=result['label_writer_sha256'],
                participant_revision=result['participant_revision'])


@app.function(image=sim_image, cpu=1, memory=2048, volumes={'/data': vol},
              timeout=2400, retries=0, scaledown_window=2)
def render_wave(jobs, run_id):
    from data_pipeline.modular_perception.eligibility import make_allowlist
    output = Path('/data/frames') / run_id
    output.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    for result in render_shard.starmap(jobs, return_exceptions=True, order_outputs=False):
        if isinstance(result, Exception):
            failures.append(repr(result))
        else:
            results.append(result)
        report = make_allowlist(results, run_id)
        report['failures'] = failures
        report['completed_shards'] = len(results)
        save_json(output / 'progress.json', report)
        if report['eligible'] and not (output / 'eligible-10k.json').exists():
            save_json(output / 'eligible-10k.json', report)
            writers = {r['label_writer_sha256'] for r in results}
            revisions = {r['participant_revision'] for r in results}
            if len(writers) != 1 or revisions != {'60b22acaa2deda6b93b18d8af04e178f62a7c561'}:
                raise ValueError('Mixed label writer or participant revisions')
            save_json(output / 'production_approval.json', dict(report,
                schema='modular-production-approval-v1', status='APPROVED',
                production_run_id=run_id, run_root=str(output),
                label_writer_sha256=next(iter(writers)), participant_revision=next(iter(revisions))))
        vol.commit()
        print(json.dumps({k: report[k] for k in ('completed_shards', 'images', 'counts', 'eligible', 'failures')}), flush=True)
    save_json(output / 'final.json', report)
    vol.commit()
    if failures:
        raise RuntimeError(f'{len(failures)} shards failed: {failures[:3]}')
    return report


@app.local_entrypoint()
def render(tasks_file: str = 'tasks.txt', variation: str = 'eval', seeds_per_shard: int = 25,
           shards_per_task: int = 7, seed_base: int = 100000, run_id: str = '',
           packdir: str = '/app/configs/modular_coverage/packs/coverage', task_limit: int = 0):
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
    forecast = len(jobs) * 900 / 3600 * (2 * .04730 + 4 * .008)
    # Pilot + render + one audit coordinator; reserve $15 for 24h Volume storage,
    # and $10 for startup/validation. Zero automatic retries; no GPU allocation.
    reservation = forecast + 2400 / 3600 * (.04730 + 2 * .008) + 25
    if reservation > 90:
        raise ValueError(f'Render reservation ${reservation:.2f} exceeds lane ceiling $90')
    output = ROOT / '.local/modular-v2' / run_id
    output.mkdir(parents=True, exist_ok=False)
    launch = {'run_id': run_id, 'jobs': len(jobs), 'task_count': len(tasks),
        'parents': len(jobs) * seeds_per_shard, 'expected_images': len(jobs) * seeds_per_shard * 6,
        'max_containers': 500, 'cpu_per_worker': 2, 'render_timeout_s': 900,
        'compute_reservation_usd': forecast, 'reservation_usd': reservation,
        'additional_ceiling_usd': 90, 'automatic_retries': 0,
        'volume': VOLUME, 'packdir': packdir, 'profile': variation,
        'shard_jobs': jobs, 'code_revision': os.environ.get('RC_CODE_REVISION', 'uncommitted')}
    save_json(output / 'launch.json', launch)
    result = render_wave.remote(jobs, run_id)
    save_json(output / 'metrics.json', result)
    print(json.dumps({k: result[k] for k in ('images', 'counts', 'completed_shards', 'eligible')}))
