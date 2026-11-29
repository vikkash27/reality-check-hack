"""Stage the59 audited real sources separately from commanded-target simulation."""
from pathlib import Path
import asyncio
import json
import subprocess
import time
import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app = modal.App('rc-modular-f-real-proxy')
volume = modal.Volume.from_name('rc-modular-demos-20261129-f1')
if modal.is_local():
    image = (modal.Image.from_registry('ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4', setup_dockerfile_commands=['USER root', 'ENTRYPOINT []'])
        .env({'PYTHONPATH': '/app', 'HF_HOME': '/tmp/hf', 'HF_DATASETS_CACHE': '/tmp/hf/datasets', 'OMP_NUM_THREADS': '2'})
        .add_local_dir(ROOT / 'data_pipeline', '/app/data_pipeline', ignore=['__pycache__'])
        .add_local_dir(ROOT / 'training/modular_imitation', '/app/training/modular_imitation', ignore=['__pycache__'])
        .add_local_file(ROOT / 'docs/team/modular/lanes/F/evidence/real59-proxy-intake.json', '/app/real59-intake.json'))
else:
    image = modal.Image.debian_slim()


@app.function(image=image, cpu=4, memory=8192, volumes={'/data': volume}, secrets=[modal.Secret.from_name('huggingface')], timeout=1800, max_containers=8, retries=2, scaledown_window=2)
def shard(intake, run_id):
    volume.reload()
    request = Path('/tmp/intake.json')
    request.write_text(json.dumps(intake))
    output = Path('/data/real-proxy') / run_id / 'shards' / intake['source_sha256'][:24]
    source_script = Path('/tmp/stage_source.py')
    source_script.write_text("from huggingface_hub import hf_hub_download\nfrom pathlib import Path\nimport json\nx=json.loads(Path('/tmp/intake.json').read_text())\np=hf_hub_download('w3joe/reality-check-dataset',x['source_path'],repo_type='dataset',revision='39a058fa0a71ab0ae60dbdc14a83bab9e4964551')\nPath('/tmp/source-path.txt').write_text(p)\n")
    subprocess.run(['/opt/venv/bin/python', str(source_script)], check=True)
    source = Path('/tmp/source-path.txt').read_text()
    command = ['/opt/venv/bin/python', '-m', 'data_pipeline.modular_coverage.export_demos', '--input', str(request), '--output', str(output), '--repo-id', 'vikkash27/real59-' + intake['source_sha256'][:24], '--real-source', source]
    subprocess.run(command, check=True)
    result = json.loads((output / 'conversion.json').read_text())
    volume.commit()
    return dict(output=str(output), conversion=result)


@app.function(image=image, cpu=4, memory=8192, volumes={'/data': volume}, timeout=1800, max_containers=1, retries=0, scaledown_window=2)
def aggregate(shards, run_id):
    volume.reload()
    request = Path('/tmp/shards.json')
    request.write_text(json.dumps([row['output'] for row in shards]))
    output = Path('/data/real-proxy') / run_id / 'dataset'
    command = ['/opt/venv/bin/python', '-m', 'data_pipeline.modular_coverage.export_demos', '--input', str(request), '--output', str(output), '--repo-id', 'vikkash27/' + run_id, '--aggregate']
    subprocess.run(command, check=True)
    result = json.loads((output / 'conversion.json').read_text())
    volume.commit()
    return dict(output=str(output), conversion=result)


@app.function(image=image, cpu=1, memory=2048, volumes={'/data': volume}, timeout=7200, max_containers=1, retries=0)
async def collect(run_id):
    intake = json.loads(Path('/app/real59-intake.json').read_text())
    root = Path('/data/real-proxy') / run_id
    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    await volume.reload.aio()
    record = root / 'calls.json'
    if record.exists():
        calls = json.loads(record.read_text())
        if {row['source_path'] for row in calls} != {row['source_path'] for row in intake['episodes']}:
            raise ValueError('Real source resume lineage differs')
        handles = [modal.FunctionCall.from_id(row['call_id']) for row in calls]
    else:
        handles = await asyncio.gather(*(shard.spawn.aio(row, run_id) for row in intake['episodes']))
        record.write_text(json.dumps([dict(source_path=row['source_path'], call_id=call.object_id) for row, call in zip(intake['episodes'], handles)], indent=2))
        await volume.commit.aio()
    results, errors = [], []
    for future in asyncio.as_completed([asyncio.ensure_future(call.get.aio()) for call in handles]):
        try:
            results.append(await future)
        except Exception as exc:
            errors.append(repr(exc))
        report = dict(completed=len(results), errors=errors, elapsed_seconds=time.time()-started, outputs=results)
        (root / 'progress.json').write_text(json.dumps(report, indent=2))
        await volume.commit.aio()
        print(json.dumps(dict(completed=len(results), failed=len(errors))), flush=True)
    if errors:
        raise RuntimeError('Some real-source proxy shards failed')
    record = root / 'aggregate-call.json'
    if record.exists():
        call = modal.FunctionCall.from_id(json.loads(record.read_text())['call_id'])
    else:
        call = await aggregate.spawn.aio(results, run_id)
        record.write_text(json.dumps(dict(call_id=call.object_id)))
        await volume.commit.aio()
    return await call.get.aio()
