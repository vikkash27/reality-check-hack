"""Publish500 accepted demos from the healthy run without duplicating its jobs."""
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


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def content_id(rows):
    identity = dict(episodes=[(row['parent_id'], row['archive_sha256']) for row in rows], exporter_files=PINNED_EXPORT_HASHES)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@app.function(image=image, cpu=1, memory=2048, volumes={'/data': volume}, timeout=21600, max_containers=1, retries=0)
async def publish(run_id='f-demo-production-20261129-0139'):
    root = Path('/data/demos') / run_id
    snapshot = Path('/data/snapshots') / run_id / 'accepted-500'
    manifest = root / 'accepted-500.json'
    while True:
        await volume.reload.aio()
        if manifest.exists():
            frozen = json.loads(manifest.read_text())
            rows = frozen['receipts']
            break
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
    for index in range(0, 500, 32):
        block = rows[index:index + 32]
        key = content_id(block)
        record = Path('/data/export-calls') / (key + '.json')
        if len(block) == 32:
            # The existing collector owns every full block. Reuse its exact handle.
            while not record.exists():
                await asyncio.sleep(5)
                await volume.reload.aio()
            call = modal.FunctionCall.from_id(json.loads(record.read_text())['call_id'])
        elif record.exists():
            call = modal.FunctionCall.from_id(json.loads(record.read_text())['call_id'])
        else:
            call = await export_fn.spawn.aio(run_id, 'accepted-500', index // 32, block)
            write_json(record, dict(call_id=call.object_id, content_id=key, parent_ids=[row['parent_id'] for row in block], owner='accepted-500-publisher'))
            await volume.commit.aio()
        handles.append(call)
        handle_ids.append(json.loads(record.read_text())['call_id'])
    write_json(snapshot / 'export_calls.json', handle_ids)
    await volume.commit.aio()
    shards = await asyncio.gather(*(call.get.aio() for call in handles))
    await volume.reload.aio()
    aggregate_record = snapshot / 'aggregate_call.json'
    if aggregate_record.exists():
        call = modal.FunctionCall.from_id(json.loads(aggregate_record.read_text())['call_id'])
    else:
        aggregate_fn = modal.Function.from_name('rc-modular-f-demos', 'aggregate_snapshot')
        call = await aggregate_fn.spawn.aio(run_id, 'accepted-500', [row['output'] for row in shards])
        write_json(aggregate_record, dict(call_id=call.object_id, owner='accepted-500-publisher'))
        await volume.commit.aio()
    result = await call.get.aio()
    print(json.dumps(dict(stage='published500', result=result)), flush=True)
    return result
