"""Publish frozen training demo snapshots using the collector's existing calls."""
from pathlib import Path
import asyncio
import hashlib
import json
import time
import modal

app = modal.App('rc-modular-f-starter-publisher')
volume = modal.Volume.from_name('rc-modular-demos-20261129-f1')
PINNED_EXPORT_HASHES = {"export_demos.py": "5a651fcc8aa5f6b0275c100cd5f3fced70bf352e4a61cc04cc3c39b05620fb44", "compact.py": "befe1531718e55790df9eb58db4adb3d010464263c2b355bc23e513f99b0a333", "convert.py": "b9705cecd9b8d6e347157f0444af5032a95d0a85118498f139b78df665117c9f"}
image = modal.Image.debian_slim(python_version='3.11')
MILESTONES = (500, 1000, 3000)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def content_id(rows):
    identity = dict(episodes=[(row['parent_id'], row['archive_sha256']) for row in rows], exporter_files=PINNED_EXPORT_HASHES)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@app.function(image=image, cpu=1, memory=2048, volumes={'/data': volume}, timeout=21600, max_containers=1, retries=0)
async def publish(run_id='f-demo-production-20261129-0139', recover_timeouts=False, count=500):
    if count not in MILESTONES:
        raise ValueError(f'Unsupported snapshot size: {count}')
    root = Path('/data/demos') / run_id
    snapshots = Path('/data/snapshots') / run_id
    snapshot_id = f'accepted-{count}'
    snapshot = snapshots / snapshot_id
    manifest = root / f'{snapshot_id}.json'
    while True:
        await volume.reload.aio()
        if manifest.exists():
            frozen = json.loads(manifest.read_text())
            rows = frozen['receipts']
            if len(rows) != count or frozen['count'] != count:
                raise ValueError(f'Frozen membership size differs: {snapshot_id}')
            break
        if count != 500:
            await asyncio.sleep(30)
            continue
        progress = json.loads((root / 'progress.json').read_text())
        rows = [row for row in progress['receipts'] if row['accepted']][:500]
        if len(rows) == 500:
            if len({row['parent_id'] for row in rows}) != 500 or len({row['seed'] for row in rows}) != 500:
                raise ValueError('Duplicate500 source membership')
            frozen = dict(run_id=run_id, count=500, receipts=rows, created_unix=time.time(), source='committed controller accepted receipts')
            write_json(manifest, frozen)
            await volume.commit.aio()
            break
        print(json.dumps(dict(stage='waiting_for500', accepted=len(rows), observed_unix=time.time())), flush=True)
        await asyncio.sleep(30)
    export_fn = modal.Function.from_name('rc-modular-f-demos', 'export_shard')
    handles = []
    handle_ids = []
    recovery_lock = asyncio.Lock()
    replacement_fn = export_fn.with_options(timeout=5400, retries=2, max_containers=1) if recover_timeouts else None
    for index in range(0, count, 32):
        block = rows[index:index + 32]
        key = content_id(block)
        record = Path('/data/export-calls') / (key + '.json')
        if len(block) == 32 or count != 500:
            # The collector owns every full block and the 1,000/3,000 tails.
            while not record.exists():
                await asyncio.sleep(5)
                await volume.reload.aio()
            call = modal.FunctionCall.from_id(json.loads(record.read_text())['call_id'])
        elif record.exists():
            call = modal.FunctionCall.from_id(json.loads(record.read_text())['call_id'])
        else:
            call = await export_fn.spawn.aio(run_id, snapshot_id, index // 32, block)
            write_json(record, dict(call_id=call.object_id, content_id=key, parent_ids=[row['parent_id'] for row in block], owner=f'{snapshot_id}-publisher'))
            await volume.commit.aio()
        saved = json.loads(record.read_text())
        if saved['parent_ids'] != [row['parent_id'] for row in block]:
            raise ValueError(f'Saved block membership differs: {key}')
        handles.append((index // 32, block, key, saved['call_id'], call))
        handle_ids.append(saved['call_id'])
    write_json(snapshot / 'export_calls.json', handle_ids)
    await volume.commit.aio()

    async def get_shard(index, block, key, original_id, original_call):
        try:
            return await original_call.get.aio()
        except modal.exception.FunctionTimeoutError as error:
            if replacement_fn is None:
                raise
            terminal_error = str(error)

        async with recovery_lock:
            await volume.reload.aio()
            output = Path('/data/v3-shards') / key
            ready_path = output / 'READY.json'
            if ready_path.is_file():
                ready = json.loads(ready_path.read_text())
                conversion_path = output / 'conversion.json'
                conversion_bytes = conversion_path.read_bytes()
                input_sha = hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()
                if (ready['status'] != 'READY' or ready['input_sha256'] != input_sha
                        or ready['files_sha256']['conversion.json'] != hashlib.sha256(conversion_bytes).hexdigest()):
                    raise ValueError(f'Committed result differs for timed-out block {key}')
                return dict(output=str(output), conversion=json.loads(conversion_bytes))

            recovery_path = snapshot / 'recovery' / (key + '.json')
            receipts = [snapshots / f'accepted-{size}' / 'recovery' / recovery_path.name for size in MILESTONES]
            previous_path = next((path for path in receipts if path.is_file()), None)
            if previous_path is not None:
                previous = json.loads(previous_path.read_text())
                if previous['original_call_id'] != original_id or previous['content_id'] != key:
                    raise ValueError(f'Saved recovery lineage differs for block {key}')
                replacement_id = previous['replacement_call_id']
            else:
                replacement = await replacement_fn.spawn.aio(run_id, f'{snapshot_id}-recovery', index, block)
                replacement_id = replacement.object_id
                receipt = dict(original_call_id=original_id, replacement_call_id=replacement_id,
                               original_error=terminal_error, content_id=key, started_unix=time.time(),
                               shard=index, timeout_seconds=5400)
                write_json(recovery_path, receipt)
                await volume.commit.aio()
                print(json.dumps(dict(stage='recovered_converter_call', **receipt)), flush=True)
        return await modal.FunctionCall.from_id(replacement_id).get.aio()

    shards = await asyncio.gather(*(get_shard(*handle) for handle in handles))
    await volume.reload.aio()
    aggregate_record = snapshot / 'aggregate_call.json'
    if aggregate_record.exists():
        call = modal.FunctionCall.from_id(json.loads(aggregate_record.read_text())['call_id'])
    else:
        aggregate_fn = modal.Function.from_name('rc-modular-f-demos', 'aggregate_snapshot')
        call = await aggregate_fn.spawn.aio(run_id, snapshot_id, [row['output'] for row in shards])
        write_json(aggregate_record, dict(call_id=call.object_id, owner=f'{snapshot_id}-publisher'))
        await volume.commit.aio()
    result = await call.get.aio()
    print(json.dumps(dict(stage='published_snapshot', count=count, result=result)), flush=True)
    return result
