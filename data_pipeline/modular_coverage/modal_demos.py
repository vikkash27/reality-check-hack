"""Detached, split-safe successful demonstration collection on the rc-data Volume."""
from pathlib import Path
import asyncio
import json
import os
import sys
import time
import tempfile
import tarfile
import shutil
import hashlib
import subprocess
import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
vol = modal.Volume.from_name('rc-modular-demos-20261129-f1', create_if_missing=True)
app = modal.App('rc-modular-f-demos')
if modal.is_local():
    pack = Path(os.environ['RC_PARTICIPANT_PACK'])
    if not (pack / 'PUBLISHED_FROM').is_file():
        raise ValueError('Original participant pack is required')
    image = (modal.Image.debian_slim(python_version='3.11')
        .apt_install('libegl1', 'libgl1', 'libglx-mesa0', 'libgl1-mesa-dri', 'libosmesa6')
        .pip_install_from_requirements(str(ROOT / 'rc-modal/engine-requirements.txt'))
        .pip_install('av==16.1.0')
        .env({'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa', 'PYTHONPATH': '/app:/engine', 'RC_ENGINE_DIR': '/engine', 'RC_RENDER_OFFSAMPLES': '0', 'LP_NUM_THREADS': '2', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
        .add_local_dir(pack / 'engine', '/engine', ignore=['.venv', '__pycache__'])
        .add_local_dir(ROOT / 'data_pipeline', '/app/data_pipeline', ignore=['__pycache__'])
        .add_local_dir(ROOT / 'configs/modular_coverage', '/app/configs/modular_coverage')
        .add_local_dir(ROOT / 'training/modular_imitation', '/app/training/modular_imitation', ignore=['__pycache__']))
else:
    image = modal.Image.debian_slim()

if modal.is_local():
    export_image = (modal.Image.from_registry('ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4', setup_dockerfile_commands=['USER root', 'ENTRYPOINT []'])
        .env({'PYTHONPATH': '/app', 'HF_HOME': '/tmp/hf', 'HF_DATASETS_CACHE': '/tmp/hf/datasets', 'OMP_NUM_THREADS': '2'})
        .add_local_dir(ROOT / 'data_pipeline', '/app/data_pipeline', ignore=['__pycache__'])
        .add_local_dir(ROOT / 'configs/modular_coverage', '/app/configs/modular_coverage')
        .add_local_dir(ROOT / 'training/modular_imitation', '/app/training/modular_imitation', ignore=['__pycache__']))
else:
    export_image = modal.Image.debian_slim()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def capture(parent, run_id):
    from data_pipeline.modular_coverage.recorder import record_parent
    from training.modular_imitation.records import validate_episode
    vol.reload()
    capture_started = time.monotonic()
    os.environ['RC_SAFETY_STOP'] = 'enforce'
    persistent = Path('/data/demos') / run_id / 'episodes'
    persistent.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp()) / parent['parent_id']
    saved = persistent / (parent['parent_id'] + '.receipt.json')
    if saved.exists():
        receipt = json.loads(saved.read_text())
        episode = json.loads((persistent / (parent['parent_id'] + '.json')).read_text())
        lineage = ('parent_id', 'task_id', 'seed', 'profile', 'room', 'raw_seed_offset', 'source_manifest_sha256', 'source_pack_sha256')
        if any(episode.get(key) != parent[key] for key in lineage):
            raise ValueError('Retry parent lineage differs')
        if receipt['accepted']:
            with Path(receipt['output']).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != receipt['archive_sha256']:
                    raise ValueError('Retry archive checksum differs')
        return receipt
    result = record_parent('/app/configs/modular_coverage', '/engine', parent, destination, teacher='truth-v1')
    _, valid = validate_episode(destination / 'episode.json')
    if valid != result['accepted']:
        raise ValueError('admission validator disagrees')
    receipt = {key: result.get(key) for key in ('parent_id', 'task_id', 'seed', 'profile', 'room', 'success', 'accepted', 'unsupported', 'steps', 'elapsed_seconds', 'rejection', 'protective_stop')}
    receipt['output'] = str(persistent / (parent['parent_id'] + '.tar')) if valid else None
    receipt['clamped_rows'] = sum(any(abs(x-y) > 1e-8 for x, y in zip(row.get('requested_increment', [])[:6], row.get('applied_increment', [])[:6])) for row in result['frames'] if row['status'] == 'applied')
    if valid:
        from data_pipeline.modular_coverage.compact import compact_episode
        compact_started = time.monotonic()
        compact_episode(destination)
        receipt['compact_seconds'] = time.monotonic() - compact_started
        archive = persistent / (parent['parent_id'] + '.tar')
        with tarfile.open(archive, 'w') as tar:
            tar.add(destination, arcname=parent['parent_id'])
        receipt['archive_sha256'] = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
        receipt['archive_bytes'] = archive.stat().st_size
    receipt['record_seconds'] = receipt['elapsed_seconds']
    receipt['elapsed_seconds'] = time.monotonic() - capture_started
    shutil.copy2(destination / 'episode.json', persistent / (parent['parent_id'] + '.json'))
    write_json(persistent / (parent['parent_id'] + '.receipt.json'), receipt)
    shutil.rmtree(destination.parent)
    vol.commit()
    print(json.dumps(receipt), flush=True)
    return receipt


@app.function(image=image, cpu=2, memory=4096, volumes={'/data': vol}, timeout=120, max_containers=4, retries=0)
def pilot(parent, run_id):
    return capture(parent, run_id)


@app.function(image=image, cpu=2, memory=4096, volumes={'/data': vol}, timeout=1800, max_containers=100, retries=2, scaledown_window=2)
def record_one(parent, run_id):
    return capture(parent, run_id)


@app.function(image=export_image, cpu=8, memory=16384, volumes={'/data': vol}, timeout=3600, max_containers=16, retries=0, scaledown_window=2)
def export_shard(run_id, snapshot_id, shard, receipts):
    vol.reload()
    content = export_content_id(receipts)
    output = Path('/data/v3-shards') / content
    request = Path('/tmp') / f'export-{shard}.json'
    write_json(request, receipts)
    command = ['/opt/venv/bin/python', '-m', 'data_pipeline.modular_coverage.export_demos', '--input', str(request), '--output', str(output), '--repo-id', f'vikkash27/f-demos-{content[:24]}']
    subprocess.run(command, check=True)
    result = json.loads((output / 'conversion.json').read_text())
    vol.commit()
    return dict(output=str(output), conversion=result)


@app.function(image=export_image, cpu=8, memory=16384, volumes={'/data': vol}, timeout=3600, max_containers=1, retries=0, scaledown_window=2)
def aggregate_snapshot(run_id, snapshot_id, shards):
    vol.reload()
    output = Path('/data/snapshots') / run_id / snapshot_id / 'dataset'
    request = Path('/tmp/aggregate.json')
    write_json(request, shards)
    command = ['/opt/venv/bin/python', '-m', 'data_pipeline.modular_coverage.export_demos', '--input', str(request), '--output', str(output), '--repo-id', f'vikkash27/{run_id}-{snapshot_id}', '--aggregate']
    subprocess.run(command, check=True)
    result = json.loads((output / 'conversion.json').read_text())
    vol.commit()
    return dict(output=str(output), conversion=result)


def export_content_id(receipts):
    files = [ROOT / 'data_pipeline/modular_coverage/export_demos.py', ROOT / 'data_pipeline/modular_coverage/compact.py', ROOT / 'training/modular_imitation/convert.py']
    identity = dict(episodes=[(row['parent_id'], row['archive_sha256']) for row in receipts], exporter_files={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


async def ensure_shard(run_id, snapshot_id, index, receipts, cache):
    content = export_content_id(receipts)
    async def invoke():
        record = Path('/data/export-calls') / (content + '.json')
        if record.exists():
            call = modal.FunctionCall.from_id(json.loads(record.read_text())['call_id'])
        else:
            call = await export_shard.spawn.aio(run_id, snapshot_id, index, receipts)
            write_json(record, dict(call_id=call.object_id, content_id=content, parent_ids=[row['parent_id'] for row in receipts]))
            await vol.commit.aio()
        return await call.get.aio()
    if content not in cache:
        cache[content] = asyncio.create_task(invoke())
    return await cache[content]


async def publish_snapshot(run_id, snapshot_id, receipts, cache):
    shards = await asyncio.gather(*(ensure_shard(run_id, snapshot_id, index // 32, receipts[index:index + 32], cache) for index in range(0, len(receipts), 32)))
    root = Path('/data/snapshots') / run_id / snapshot_id
    record = root / 'aggregate_call.json'
    if record.exists():
        call = modal.FunctionCall.from_id(json.loads(record.read_text())['call_id'])
    else:
        call = await aggregate_snapshot.spawn.aio(run_id, snapshot_id, [row['output'] for row in shards])
        write_json(record, dict(call_id=call.object_id))
        await vol.commit.aio()
    return await call.get.aio()


@app.function(image=image, cpu=1, memory=2048, volumes={'/data': vol}, timeout=10800, max_containers=1, retries=0)
async def collect(run_id, count, pilot_only=True, offset=100):
    from data_pipeline.modular_coverage.selection import training_parents
    if pilot_only:
        parents = training_parents('/app/configs/modular_coverage', '/engine', 'ours_washer_hole', 'eval', count, offset)
    else:
        manifest = json.loads(Path('/app/configs/modular_coverage/manifest.json').read_text())
        tasks = [row['task_id'] for row in manifest['tasks'] if row['v1_split'] == 'train']
        productive = ['ours_washer_hole', 'ours_tray_w33', 'ours_tray_b16', 'ours_tray_b24', 'ours_tray_b30', 'ours_tray_n24', 'ours_tray_n30', 'ours_tray_n36', 'ours_pocket_n30', 'ours_hole_b24', 'ours_pocket_n36']
        tasks.sort(key=lambda task: task not in productive)
        parents = []
        for task in tasks:
            for profile in ('public', 'eval'):
                parents.extend(training_parents('/app/configs/modular_coverage', '/engine', task, profile, 2, offset))
        remaining = max(0, count - len(parents))
        banks = {}
        per_bank = (remaining + 2 * len(productive) - 1) // (2 * len(productive))
        if per_bank:
            for task in productive:
                for profile in ('public', 'eval'):
                    banks[task, profile] = training_parents('/app/configs/modular_coverage', '/engine', task, profile, per_bank, offset + 20)
        for index in range(per_bank):
            for task in productive:
                for profile in ('public', 'eval'):
                    parents.append(banks[task, profile][index])
        parents = parents[:count]
        if len({row['parent_id'] for row in parents}) != len(parents) or len({row['seed'] for row in parents}) != len(parents):
            raise ValueError('Duplicate training parent or seed')
    if not pilot_only and count <= 4:
        examples = [('ours_tray_b16', 'public'), ('ours_washer_hole', 'public'), ('ours_tray_n30', 'eval'), ('ours_tray_w33', 'eval')]
        parents = [training_parents('/app/configs/modular_coverage', '/engine', task, profile, 1, offset)[0] for task, profile in examples[:count]]
    print(json.dumps(dict(planned_parents=len(parents), run_id=run_id)), flush=True)
    output = Path('/data/demos') / run_id
    await vol.reload.aio()
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'plan.json'
    if plan_path.exists():
        previous = json.loads(plan_path.read_text())
        if previous['parents'] != parents or previous['teacher'] != 'truth-v1':
            raise ValueError('Resume plan lineage differs')
        started = previous['started_unix']
    else:
        started = time.time()
        write_json(plan_path, dict(run_id=run_id, parents=parents, teacher='truth-v1', pilot_only=pilot_only, started_unix=started, budget_cap_usd=125))
        await vol.commit.aio()
    calls_path = output / 'calls.json'
    calls = json.loads(calls_path.read_text()) if calls_path.exists() else []
    known_calls = {row['parent_id']: row for row in calls}
    receipts, errors, finished = [], [], set()
    for parent in parents:
        path = output / 'episodes' / (parent['parent_id'] + '.receipt.json')
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if row['parent_id'] != parent['parent_id']:
            raise ValueError('Committed leaf parent differs')
        if row['accepted']:
            with Path(row['output']).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != row['archive_sha256']:
                    raise ValueError('Committed leaf archive differs')
        receipts.append(row)
        finished.add(parent['parent_id'])
    pending, exports, shard_cache = {}, {}, {}
    streamed_blocks = set()
    progress_path = output / 'progress.json'
    previous_progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    progress = dict(run_id=run_id, receipts=receipts, errors=errors, elapsed_seconds=time.time() - started, counts=dict(attempted=len(receipts), accepted=sum(bool(row['accepted']) for row in receipts)))
    for row in previous_progress.get('errors', []):
        if isinstance(row, dict):
            errors.append(row)
            finished.add(row['parent_id'])
    for parent in parents:
        if parent['parent_id'] in finished or parent['parent_id'] not in known_calls:
            continue
        call = modal.FunctionCall.from_id(known_calls[parent['parent_id']]['call_id'])
        pending[asyncio.ensure_future(call.get.aio())] = parent
    queue = [parent for parent in parents if parent['parent_id'] not in finished and parent['parent_id'] not in known_calls]
    exported_smoke = (Path('/data/snapshots') / run_id / 'export-smoke/dataset/READY.json').exists()
    concurrency = 100 if exported_smoke or len(parents) <= 4 else 64
    last_commit = 0.0
    fn = pilot if pilot_only else record_one
    while queue or pending:
        spent = (sum(row['elapsed_seconds'] + 30 for row in receipts) + 5400 * len(errors)) / 3600 * .1266
        allowed = max(0, int((110 - spent) * 3600 / (5400 * .1266)) - len(pending))
        accepted_count = sum(bool(row['accepted']) for row in receipts)
        capacity = min(concurrency - len(pending), allowed, len(queue)) if accepted_count < 3000 else 0
        if capacity > 0:
            wave, queue = queue[:capacity], queue[capacity:]
            handles = await asyncio.gather(*(fn.spawn.aio(parent, run_id) for parent in wave))
            for parent, call in zip(wave, handles):
                calls.append(dict(parent_id=parent['parent_id'], call_id=call.object_id, started_unix=time.time()))
                pending[asyncio.ensure_future(call.get.aio())] = parent
            write_json(calls_path, calls)
            await vol.commit.aio()
        if not pending:
            break
        done, _ = await asyncio.wait(pending, timeout=60, return_when=asyncio.FIRST_COMPLETED)
        for future in done:
            parent = pending.pop(future)
            try:
                receipts.append(future.result())
            except Exception as exc:
                errors.append(dict(parent_id=parent['parent_id'], error=repr(exc)))
            finished.add(parent['parent_id'])
        counts = dict(attempted=len(receipts), successful=sum(bool(row['success']) for row in receipts), accepted=sum(bool(row['accepted']) for row in receipts), unsupported=sum(bool(row['unsupported']) for row in receipts), failed_jobs=len(errors), active=len(pending), queued=len(queue))
        spent = (sum(row['elapsed_seconds'] + 30 for row in receipts) + 5400 * len(errors)) / 3600 * .1266
        progress = dict(run_id=run_id, volume='rc-modular-demos-20261129-f1', counts=counts, receipts=receipts, errors=errors, elapsed_seconds=time.time()-started, measured_worker_cost_usd=spent, maximum_outstanding_usd=len(pending) * 5400 / 3600 * .1266, updated_unix=time.time())
        if len(finished) % 20 == 0 or time.time() - last_commit >= 60 or not pending:
            write_json(progress_path, progress)
            await vol.commit.aio()
            last_commit = time.time()
            print(json.dumps({key: progress[key] for key in ('run_id', 'counts', 'elapsed_seconds', 'measured_worker_cost_usd')}), flush=True)
        accepted_rows = [row for row in receipts if row['accepted']][:3000]
        for block in range(len(accepted_rows) // 32):
            if block not in streamed_blocks:
                streamed_blocks.add(block)
                asyncio.create_task(ensure_shard(run_id, 'stream', block, accepted_rows[block * 32:(block + 1) * 32], shard_cache))
        for threshold in (1000, 3000):
            milestone = output / f'accepted-{threshold}.json'
            if counts['accepted'] >= threshold and not milestone.exists():
                accepted = [row for row in receipts if row['accepted']][:threshold]
                write_json(milestone, dict(run_id=run_id, count=threshold, receipts=accepted, created_unix=time.time()))
                await vol.commit.aio()
            destination = Path('/data/snapshots') / run_id / f'accepted-{threshold}/dataset/READY.json'
            if milestone.exists() and threshold not in exports and not destination.exists():
                accepted = json.loads(milestone.read_text())['receipts']
                exports[threshold] = asyncio.create_task(publish_snapshot(run_id, f'accepted-{threshold}', accepted, shard_cache))
        if not exported_smoke and len(parents) > 4 and len(finished) >= 32 and counts['accepted'] >= 2:
            accepted = [row for row in receipts if row['accepted']][:2]
            await publish_snapshot(run_id, 'export-smoke', accepted, shard_cache)
            exported_smoke = True
            concurrency = 100
    if exports:
        progress['published_snapshots'] = await asyncio.gather(*exports.values())
    write_json(output / 'final.json', progress)
    await vol.commit.aio()
    return progress


@app.local_entrypoint()
def launch(run_id: str, count: int = 1, pilot_only: bool = True, offset: int = 100):
    call = collect.spawn(run_id, count, pilot_only, offset)
    print(json.dumps(dict(root_call_id=call.object_id, run_id=run_id)), flush=True)
    print(json.dumps(call.get()), flush=True)
