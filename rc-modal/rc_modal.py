"""Parallel Reality Check generation and training with immutable Volume outputs."""
from pathlib import Path
import json
import os
import time
import uuid

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PACK = ROOT / '.local/contestant-pack'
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
    return {'task': task_id, 'seed0': seed0, 'output': str(directory),
            'images': result['images'], 'parents': result['parents'],
            'elapsed_s': result['elapsed_s']}


@app.local_entrypoint()
def render(tasks_file: str = 'tasks.txt', variation: str = 'eval', seeds_per_shard: int = 25,
           shards_per_task: int = 7, seed_base: int = 100000, run_id: str = '',
           packdir: str = '/app/configs/modular_coverage/packs/coverage', task_limit: int = 0):
    path = Path(tasks_file)
    if not path.exists():
        path = HERE / tasks_file
    tasks = [t.strip() for t in path.read_text().splitlines() if t.strip()]
    if task_limit:
        tasks = tasks[:task_limit]
    if not 1 <= seeds_per_shard <= 50:
        raise ValueError('Use 1–50 seeds per shard')
    run_id = run_id or time.strftime('modular-%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:6]
    jobs = [(task, seed_base + 10000 * index + shard * seeds_per_shard,
             seeds_per_shard, variation, run_id, packdir)
            for index, task in enumerate(tasks) for shard in range(shards_per_task)]
    # Worst-case timeout reservation, including all retries (none are implicit).
    forecast = len(jobs) * 900 / 3600 * (2 * .04730 + 4 * .008)
    if forecast > 800:
        raise ValueError(f'Render reservation ${forecast:.2f} requires a revised launch size')
    output = ROOT / '.local/modular-v2' / run_id
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / 'launch.json', {'run_id': run_id, 'jobs': len(jobs),
        'task_count': len(tasks), 'parents': len(jobs) * seeds_per_shard,
        'expected_images': len(jobs) * seeds_per_shard * 6,
        'max_containers': 500, 'cpu_per_worker': 2, 'reservation_usd': forecast,
        'volume': VOLUME, 'packdir': packdir, 'profile': variation})
    results, failures = [], []
    for result in render_shard.starmap(jobs, return_exceptions=True):
        if isinstance(result, Exception):
            failures.append(repr(result))
        else:
            results.append(result)
        save_json(output / 'metrics.json', {'completed_shards': len(results),
            'failed_shards': failures, 'images': sum(r['images'] for r in results),
            'results': results})
        print(json.dumps({'completed': len(results), 'failed': len(failures),
                          'images': sum(r['images'] for r in results)}), flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} shards failed; see {output}')
