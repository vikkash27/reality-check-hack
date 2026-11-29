"""V0 production perception training, bounded to two single-H100 workers.

Examples (all use an absolute UTC deadline and durable local budget ledger):
 modal run rc-modal/rc_training.py --stage freeze --approval /data/frames/RUN/production_approval.json --dataset /data/datasets/RUN-first10k --job-id freeze-RUN --deadline-utc ISO
 modal run --detach rc-modal/rc_training.py --stage smoke --kind segment --dataset /data/datasets/RUN-first10k --job-id seg-smoke-RUN --deadline-utc ISO
 modal run --detach rc-modal/rc_training.py --stage train --kind segment --dataset /data/datasets/RUN-first10k --smoke-output /data/training/seg-smoke-RUN --job-id seg-RUN --deadline-utc ISO
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import threading
from functools import wraps

import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.modular_perception.v0_launch import PROFILES, reserve, reservation, artifact_path

app = modal.App('rc-modular-perception-training-v0')
volume = modal.Volume.from_name('rc-data', create_if_missing=False)
base = (modal.Image.debian_slim(python_version='3.11')
        .pip_install('numpy==2.2.6', 'pillow==11.3.0')
        .env({'PYTHONPATH': '/app', 'PYTHONDONTWRITEBYTECODE': '1',
              'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
              'WANDB_DISABLED': 'true', 'YOLO_CONFIG_DIR': '/tmp/ultralytics'}))
# Pretrained assets are downloaded while building the image, never implicitly in training.
gpu_runtime = (base.apt_install('libgl1', 'libglib2.0-0')
    .pip_install('torch==2.9.1', 'torchvision==0.24.1', index_url='https://download.pytorch.org/whl/cu128')
    .pip_install('ultralytics==8.4.216', 'opencv-python-headless==4.13.0.92')
    .run_commands("mkdir -p /opt/weights && cd /opt/weights && python -c \"from ultralytics import YOLO; YOLO('yolo11s-seg.pt'); YOLO('yolo11s-pose.pt'); from ultralytics.utils.checks import check_font; check_font('Arial.ttf')\"")
)

def mounted(image):
    return (image
        .add_local_dir(ROOT / 'training' / 'modular_perception', '/app/training/modular_perception', ignore=['__pycache__'])
        .add_local_dir(ROOT / 'data_pipeline' / 'modular_perception', '/app/data_pipeline/modular_perception', ignore=['__pycache__']))

gpu_image = mounted(gpu_runtime)
export_image = mounted(gpu_runtime.pip_install('onnx==1.19.1', 'onnxruntime==1.23.2'))
cpu_image = (base
    .add_local_dir(ROOT / 'training' / 'modular_perception', '/app/training/modular_perception', ignore=['__pycache__'])
    .add_local_dir(ROOT / 'data_pipeline' / 'modular_perception', '/app/data_pipeline/modular_perception', ignore=['__pycache__']))


def save(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def safe_data(path):
    return artifact_path(path)


@app.function(image=cpu_image, cpu=(2, 2), memory=(16384, 16384),
              volumes={'/data': volume}, timeout=1800, retries=0, max_containers=2,
              scaledown_window=2)
def freeze_snapshot(approval: str, dataset: str, minimum_images: int = 3000):
    from training.modular_perception.v0_certify import freeze
    started = time.monotonic()
    result = freeze(safe_data(approval), safe_data(dataset), minimum_images=minimum_images)
    volume.commit()
    return dict(certificate=result, elapsed_seconds=time.monotonic() - started)


@app.function(image=gpu_image, cpu=(2, 2), memory=(4096, 4096),
              volumes={'/data': volume}, timeout=600, startup_timeout=900,
              retries=0, max_containers=1, scaledown_window=2)
def runtime_preflight(job_id: str):
    import torch
    import torchvision
    import ultralytics
    from ultralytics import YOLO
    subprocess.run([sys.executable, '-c', "import modal; v=modal.Volume.from_name('rc-data'); v.commit(); print('Child Modal commit PASS')"],
                   env=dict(os.environ, PYTHONPATH='/pkg:/app:' + os.environ.get('PYTHONPATH', '')),
                   check=True, timeout=60)
    rows = {}
    for name in ('yolo11s-seg.pt', 'yolo11s-pose.pt'):
        path = Path('/opt/weights') / name
        model = YOLO(str(path))
        rows[name] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                          task=model.task, bytes=path.stat().st_size)
    if ultralytics.__version__ != '8.4.216':
        raise RuntimeError('Pinned Ultralytics version mismatch')
    result = dict(status='PASS', gpu_training=False, ultralytics=ultralytics.__version__,
                  torch=str(torch.__version__), torchvision=str(torchvision.__version__), assets=rows)
    save(safe_data('/data/training/' + job_id) / 'runtime_preflight.json', result)
    volume.commit()
    return result


@app.function(image=export_image, cpu=(4,4), memory=(8192,8192),
              volumes={'/data':volume}, timeout=600, startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2)
def export_onnx(checkpoint: str, dataset: str, job_id: str, kind: str):
    from training.modular_perception.export import export_checkpoint
    result = export_checkpoint(safe_data(checkpoint), safe_data(dataset),
                               safe_data('/data/exports/perception/' + job_id), kind=kind)
    volume.commit()
    return result


@app.function(image=gpu_image,cpu=(2,2),memory=(4096,4096),
              volumes={'/data':volume},timeout=600,startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2)
def inspect_checkpoint(checkpoint: str, dataset: str, job_id: str):
    import torch
    import numpy as np
    from PIL import Image,ImageOps
    from ultralytics import YOLO
    model=YOLO(str(safe_data(checkpoint)))
    module=model.model.float().eval()
    bad={name:int((~torch.isfinite(value)).sum()) for name,value in module.state_dict().items()
         if not torch.isfinite(value).all()}
    image=next((safe_data(dataset)/model.task/'images/val').glob('*.png'))
    rgb=Image.open(image).convert('RGB')
    rgb=ImageOps.pad(rgb,(640,640),color=(114,114,114))
    tensor=torch.from_numpy(np.asarray(rgb).copy().transpose(2,0,1)[None]).float()/255.
    with torch.no_grad():
        raw=module(tensor)
    def tensor_summary(value):
        if isinstance(value,torch.Tensor):
            return dict(shape=list(value.shape),finite=bool(torch.isfinite(value).all()),
                        nonfinite=int((~torch.isfinite(value)).sum()))
        if isinstance(value,(list,tuple)):
            return [tensor_summary(x) for x in value]
        if isinstance(value,dict):
            return {key:tensor_summary(x) for key,x in value.items()}
        return str(type(value))
    result=dict(checkpoint=checkpoint,nonfinite_state=bad,outputs=tensor_summary(raw),
                image=str(image),diagnostic_only=True)
    save(safe_data('/data/training/'+job_id)/'checkpoint_inspection.json',result)
    volume.commit()
    return result


def bounded_command(command, timeout):
    process = subprocess.Popen(command, env=dict(os.environ, PYTHONPATH='/pkg:/app:' + os.environ.get('PYTHONPATH', '')),
                               cwd='/app', start_new_session=True)
    try:
        returncode = process.wait(timeout=timeout)
    except BaseException:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def bounded_training_retry(function):
    @wraps(function)
    def guarded(kind, dataset, job_id, smoke, smoke_output, resume, deadline_utc):
        if smoke:
            return function(kind,dataset,job_id,smoke,smoke_output,resume,deadline_utc)
        # This admission survives a Volume stall and container termination.
        admission_store=modal.Dict.from_name('rc-v0-training-admissions',create_if_missing=True)
        proposed=dict(dataset=dataset,kind=kind,attempts=0,
            deadline_unix=min(time.time()+5280,
                datetime.fromisoformat(deadline_utc.replace('Z','+00:00')).timestamp()-120))
        admission_store.put(job_id,proposed,skip_if_exists=True)
        admission=admission_store.get(job_id)
        if admission['dataset']!=dataset or admission['kind']!=kind:
            raise ValueError('Durable retry admission identity mismatch')
        admission['attempts']+=1
        if admission['attempts']>3 or time.time()>=admission['deadline_unix']:
            raise TimeoutError('Durable cumulative training admission exhausted')
        admission_store.put(job_id,admission)
        # Termination also bounds a hung commit/import; retries retain the same deadline.
        watchdog=threading.Timer(admission['deadline_unix']-time.time()+120,lambda:os._exit(124))
        watchdog.daemon=True;watchdog.start()
        try:
            return function(kind,dataset,job_id,smoke,smoke_output,resume,deadline_utc)
        finally:
            watchdog.cancel()
    return guarded


@bounded_training_retry
def run_training(kind, dataset, job_id, smoke, smoke_output, resume, deadline_utc):
    from training.modular_perception.v0_certify import verify_certificate, freeze_smoke_pilot
    profile = kind + '-smoke' if smoke else kind
    configuration = PROFILES[profile]
    remaining = (datetime.fromisoformat(deadline_utc.replace('Z', '+00:00')) -
                 datetime.now(timezone.utc)).total_seconds()
    if remaining < configuration['timeout'] + 30:
        raise ValueError('Deadline guard failed after container startup')
    dataset = safe_data(dataset)
    if smoke and str(dataset) == f'/data/datasets/pilotd-smoke-only-{kind}':
        certificate = freeze_smoke_pilot(dataset)
        volume.commit()
    else:
        certificate = verify_certificate(dataset)
    trainer_module = 'v0_pose_train' if kind == 'pose' else 'v0_segment_train'
    training_source = sha256(Path('/app/training/modular_perception/'+trainer_module+'.py').read_bytes()).hexdigest()
    output = safe_data('/data/training/' + job_id)
    if not smoke:
        smoke_root = safe_data(smoke_output)
        gate = json.loads((smoke_root / 'wrapper_result.json').read_text())
        if gate['status'] != 'PASS' or gate['kind'] != kind or not gate['smoke']:
            raise ValueError('Real bounded smoke must pass before full training')
        if gate.get('approval_sha256') != certificate['approval_sha256']:
            raise ValueError('Smoke used an unauthorized different immutable snapshot')
        if gate['training_source_sha256'] != training_source:
            raise ValueError('Training implementation changed after smoke; rerun the real smoke')
    output.mkdir(parents=True, exist_ok=True)
    admission_path = output / 'retry_admission.json'
    cumulative_deadline = (datetime.now(timezone.utc).timestamp() + configuration['timeout'] - 120 if smoke else
        modal.Dict.from_name('rc-v0-training-admissions').get(job_id)['deadline_unix'])
    if admission_path.exists():
        admission = json.loads(admission_path.read_text())
        if admission['dataset_sha256'] != certificate['snapshot_sha256'] or admission['training_source_sha256'] != training_source:
            raise ValueError('Retry dataset/trainer identity changed')
        cumulative_deadline = admission['cumulative_deadline_unix']
        admission['attempts'] += 1
        if admission['attempts'] > (1 if smoke else 3):
            raise RuntimeError('Retry admission exhausted')
        completed = output/'wrapper_result.json'
        if completed.exists():
            return json.loads(completed.read_text())
        manifest = output/'training_manifest.json'
        if manifest.exists() and not resume:
            history = output/'epoch_metrics.jsonl'
            rows = [json.loads(row) for row in history.read_text().splitlines()] if history.exists() else []
            candidates = [(row, output/'weights'/f"epoch{row['epoch']-1}.pt") for row in reversed(rows)]
            for row, checkpoint in candidates:
                if checkpoint.is_file() and sha256(checkpoint.read_bytes()).hexdigest() == row['checkpoint_sha256']:
                    resume = str(checkpoint)
                    admission['resume_epoch'] = row['epoch']
                    admission['resume_sha256'] = row['checkpoint_sha256']
                    break
            if not resume:
                if rows:
                    raise RuntimeError('No exact immutable epoch checkpoint survived retry')
                manifest.rename(output/f'training_manifest.before-attempt{admission["attempts"]}.json')
    else:
        if any(output.iterdir()):
            raise FileExistsError('Preexisting output lacks bounded retry admission')
        admission = dict(attempts=1, cumulative_deadline_unix=cumulative_deadline,
            dataset_sha256=certificate['snapshot_sha256'],training_source_sha256=training_source,
            max_attempts=1 if smoke else 3,logical_training_budget_seconds=configuration['timeout']-120)
    if cumulative_deadline-time.time() < 60:
        raise TimeoutError('Cumulative v0 retry compute admission expired')
    save(admission_path,admission)
    volume.commit()
    world = 1
    batch = 16 if kind == 'segment' else 32
    epochs = 1 if smoke else (20 if kind == 'segment' else 30)
    weights = '/opt/weights/yolo11s-seg.pt' if kind == 'segment' else '/opt/weights/yolo11s-pose.pt'
    launcher = ([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                 '--nproc_per_node=4', '--max_restarts=0'] if world > 1 else [sys.executable])
    command = launcher + ['-m', 'training.modular_perception.'+trainer_module,
               '--dataset', str(dataset), '--output', str(output), '--kind', kind,
               '--weights', weights, '--epochs', str(epochs), '--batch', str(batch),
               '--imgsz', '640', '--device', '0,1,2,3' if world == 4 else '0',
               '--workers', '4' if world == 4 else '16', '--volume-name', 'rc-data']
    command += ['--slow-epoch-seconds', '1000000000']
    if resume:
        command += ['--resume', str(safe_data(resume))]
    started = time.monotonic()
    save(output / 'wrapper_launch.json', dict(command=command, job_id=job_id,
         profile=profile, timeout_s=configuration['timeout'],
         pilot_smoke_only=bool(certificate.get('smoke_only')),
         sampling=dict(train_images=certificate['counts']['train'], global_batch=batch,
                       repetition='Epoch cycling only; no image duplication or production mixing'),
         reservation_usd=reservation(profile), certificate=certificate,
         modal_task_id=os.environ.get('MODAL_TASK_ID'), modal_app_id=os.environ.get('MODAL_APP_ID')))
    volume.commit()
    # A subprocess deadline also leaves time to preserve error metadata before Modal timeout.
    try:
        bounded_command(command, min(configuration['timeout']-120, cumulative_deadline-time.time()))
        request = output / 'reduce_imgsz.request.json'
        if request.exists() and not smoke:
            fallback = json.loads(request.read_text())
            command[command.index('--imgsz') + 1] = '512'
            if '--resume' in command:
                command[command.index('--resume') + 1] = fallback['resume']
            else:
                command += ['--resume', fallback['resume']]
            remaining_s = configuration['timeout'] - 120 - (time.monotonic() - started)
            if remaining_s < 180:
                raise TimeoutError('512px resume checkpoint saved; insufficient bounded runtime remains')
            save(output / 'fallback_launch.json', dict(command=command, remaining_seconds=remaining_s))
            volume.commit()
            bounded_command(command, remaining_s)
        proofs = [json.loads((output / f'rank{rank}_training_proof.json').read_text()) for rank in range(world)]
        if any(not row['backward_observed'] or row['optimizer_updates'] < 1 or
               row['parameter_delta_abs_max'] <= 0 for row in proofs):
            raise RuntimeError('Actual finite forward/backward/parameter update missing on a rank')
        if not (output / 'metrics.json').exists() or not (output / 'weights' / 'last.pt').is_file():
            raise RuntimeError('Durable epoch metrics/checkpoint missing')
        latest_metrics = json.loads((output / 'metrics.json').read_text())
        if not smoke and latest_metrics['epoch'] < epochs:
            raise RuntimeError(f'Incomplete run: saved epoch {latest_metrics["epoch"]} of {epochs}')
        result = dict(status='PASS', kind=kind, smoke=smoke, job_id=job_id,
                      approval_sha256=certificate.get('approval_sha256'),
                      training_source_sha256=training_source,
                      pilot_smoke_only=bool(certificate.get('smoke_only')),
                      output=str(output), snapshot_sha256=certificate['snapshot_sha256'],
                      elapsed_seconds=time.monotonic() - started, rank_proofs=proofs,
                      metrics=latest_metrics)
        save(output / 'wrapper_result.json', result)
        volume.commit()
        return result
    except BaseException as error:
        save(output / 'wrapper_failure.json', dict(error=repr(error),
             elapsed_seconds=time.monotonic() - started, command=command))
        volume.commit()
        raise


@app.function(image=gpu_image, gpu='H100', cpu=(16, 16), memory=(65536, 65536),
              volumes={'/data': volume}, timeout=600, startup_timeout=900,
              retries=0, max_containers=1, scaledown_window=2)
def segment_smoke(dataset: str, job_id: str, deadline_utc: str):
    return run_training('segment', dataset, job_id, True, '', '', deadline_utc)


@app.function(image=gpu_image, gpu='H100', cpu=(16, 16), memory=(65536, 65536),
              volumes={'/data': volume}, timeout=600, startup_timeout=900,
              retries=0, max_containers=1, scaledown_window=2)
def pose_smoke(dataset: str, job_id: str, deadline_utc: str):
    return run_training('pose', dataset, job_id, True, '', '', deadline_utc)


@app.function(image=gpu_image, gpu='H100', cpu=(16, 16), memory=(65536, 65536),
              volumes={'/data': volume}, timeout=21600, startup_timeout=900,
              retries=2, max_containers=1, scaledown_window=2)
def segment(dataset: str, job_id: str, smoke_output: str, resume: str, deadline_utc: str):
    return run_training('segment', dataset, job_id, False, smoke_output, resume, deadline_utc)


@app.function(image=gpu_image, gpu='H100', cpu=(16, 16), memory=(65536, 65536),
              volumes={'/data': volume}, timeout=21600, startup_timeout=900,
              retries=2, max_containers=1, scaledown_window=2)
def pose(dataset: str, job_id: str, smoke_output: str, resume: str, deadline_utc: str):
    return run_training('pose', dataset, job_id, False, smoke_output, resume, deadline_utc)


@app.function(image=export_image, cpu=(4,4), memory=(8192,8192),
              volumes={'/data':volume}, timeout=600, startup_timeout=900,
              retries=0,max_containers=2,scaledown_window=2)
def export_epoch(job_id: str, dataset: str, kind: str, epoch: int):
    import shutil
    from training.modular_perception.dataset import verify_snapshot
    from training.modular_perception.export import export_checkpoint
    root=safe_data('/data/training/'+job_id)
    proof=json.loads((root/'rank0_training_proof.json').read_text())
    if not proof['backward_observed'] or proof['optimizer_updates']<1 or proof['parameter_delta_abs_max']<=0:
        raise ValueError('No proven optimizer update')
    rows=[json.loads(row) for row in (root/'epoch_metrics.jsonl').read_text().splitlines()]
    metric=next(row for row in rows if row['epoch']==epoch)
    if metric['nonfinite_metrics']:
        raise ValueError('Epoch has nonfinite validation metrics')
    source=root/'weights'/f'epoch{epoch-1}.pt'
    if sha256(source.read_bytes()).hexdigest()!=metric['checkpoint_sha256']:
        raise ValueError('Immutable epoch bytes differ from durable metric hash')
    frozen=safe_data('/data/training/'+job_id+f'-validated-epoch{epoch}')
    frozen.mkdir();(frozen/'weights').mkdir()
    shutil.copyfile(source,frozen/'weights/best.pt')
    shutil.copyfile(root/'training_manifest.json',frozen/'training_manifest.json')
    snapshot_hash,_=verify_snapshot(safe_data(dataset))
    receipt=dict(status='PASS',kind=kind,scope='one validated training epoch',
                 snapshot_sha256=snapshot_hash,pilot_smoke_only=False,epoch=epoch,
                 rank_proofs=[proof],metrics=metric)
    save(frozen/'wrapper_result.json',receipt)
    result=export_checkpoint(frozen/'weights/best.pt',safe_data(dataset),
        safe_data('/data/exports/perception/'+job_id+f'-epoch{epoch}-onnx'),kind=kind)
    volume.commit();return result


@app.function(image=cpu_image, cpu=(1,1), memory=(2048,2048),
              volumes={'/data':volume}, timeout=10800,startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2)
def durable_v0(plan: dict, budget: dict):
    state_path=safe_data('/data/training-watchers/'+plan['watch_id']+'/state.json')
    state=dict(status='FREEZING',plan=plan,budget=budget,handles={},completed={},errors={},
        kinds={kind:'PREPARING' for kind in ('segment','pose')},started_at=datetime.now(timezone.utc).isoformat())
    def report():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        save(state_path,state);volume.commit()
    calls={};early_exports=set()
    report()
    try:
        existing_freeze = plan.get('existing_freeze_call_id')
        for label,minimum in ([('smoke_dataset',300)] if existing_freeze else [('dataset',3000),('smoke_dataset',300)]):
            call=freeze_snapshot.spawn(plan['approval'],plan[label],minimum)
            state['handles'][label+'_freeze']=call.object_id;report()
            state['completed'][label+'_freeze']=call.get();report()
        for kind,function in [('segment',segment_smoke),('pose',pose_smoke)]:
            call=function.spawn(plan['smoke_dataset'],plan[kind+'_smoke_job'],plan['deadline_utc'])
            calls[kind+'_smoke']=call;state['handles'][kind+'_smoke']=call.object_id
            state['kinds'][kind]='SMOKE_RUNNING';report()
        if existing_freeze:
            state['handles']['dataset_freeze']=existing_freeze;report()
            state['completed']['dataset_freeze']=modal.FunctionCall.from_id(existing_freeze).get();report()
        while calls:
            volume.reload()
            for kind in ('segment','pose'):
                if state['kinds'][kind]!='TRAINING' or kind in early_exports:continue
                root=safe_data('/data/training/'+plan[kind+'_job'])
                history=root/'epoch_metrics.jsonl'
                if history.exists():
                    rows=[json.loads(row) for row in history.read_text().splitlines()]
                    valid=[row for row in rows if not row['nonfinite_metrics']]
                    if valid:
                        call=export_epoch.spawn(plan[kind+'_job'],plan['dataset'],kind,valid[0]['epoch'])
                        calls[kind+'_early_export']=call;state['handles'][kind+'_early_export']=call.object_id
                        early_exports.add(kind);report()
            for name,call in list(calls.items()):
                if name in ('segment','pose'):
                    admission_file=safe_data('/data/training/'+plan[name+'_job'])/'retry_admission.json'
                    if admission_file.exists():
                        admission=json.loads(admission_file.read_text())
                        if time.time()>admission['cumulative_deadline_unix']+120:
                            call.cancel();del calls[name]
                            state['errors'][name]='Cumulative retry watchdog expired'
                            state['kinds'][name]='TRAINING_BUDGET_STOPPED';report();continue
                try:result=call.get(timeout=0)
                except TimeoutError:continue
                except BaseException as error:
                    del calls[name];state['errors'][name]=repr(error)
                    if name.endswith('_smoke'):state['kinds'][name.split('_')[0]]='SMOKE_FAILED'
                    elif name in ('segment','pose'):state['kinds'][name]='TRAINING_FAILED'
                    report();continue
                del calls[name];state['completed'][name]=result
                kind=name.split('_')[0]
                if name.endswith('_smoke'):
                    function=segment if kind=='segment' else pose
                    train_call=function.spawn(plan['dataset'],plan[kind+'_job'],
                        '/data/training/'+plan[kind+'_smoke_job'],'',plan['deadline_utc'])
                    calls[kind]=train_call;state['handles'][kind]=train_call.object_id
                    state['kinds'][kind]='TRAINING'
                elif name in ('segment','pose'):
                    export=export_onnx.spawn('/data/training/'+plan[kind+'_job']+'/weights/best.pt',
                        plan['dataset'],plan[kind+'_job']+'-final-onnx',kind)
                    calls[kind+'_final_export']=export;state['handles'][kind+'_final_export']=export.object_id
                    state['kinds'][kind]='EXPORTING_FINAL'
                elif name.endswith('_final_export'):state['kinds'][kind]='COMPLETE_REQUIRE_HARNESS'
                report()
            if datetime.now(timezone.utc)>=datetime.fromisoformat(plan['deadline_utc'].replace('Z','+00:00')):
                for call in calls.values():call.cancel()
                raise TimeoutError('Absolute deadline')
            time.sleep(10)
        state['status']='FINISHED_REQUIRE_HARNESS';report();return state
    except BaseException as error:
        state['status']='FAILED';state['error']=repr(error);report();raise


@app.local_entrypoint()
def main(job_id: str='v0-20261129a', deadline_utc: str='2026-11-29T05:00:00Z', reuse_freeze_call: str='', original_job: str=''):
    plan=dict(watch_id=job_id,deadline_utc=deadline_utc,
        approval='/data/frames/labels-corrected-wave-20261129a/production_approval.json',
        dataset='/data/datasets/labels-corrected-wave-20261129a-v0-3000a',
        smoke_dataset='/data/datasets/labels-corrected-wave-20261129a-v0-smoke300a',
        segment_smoke_job=job_id+'-segment-smoke',pose_smoke_job=job_id+'-pose-smoke',
        segment_job=job_id+'-segment',pose_job=job_id+'-pose')
    ledger=str(ROOT/'.local/mod-training-v0/budget.json')
    profiles = [('', 'watch'),('-freeze','freeze'),('-smoke-freeze','freeze'),
            ('-segment-smoke','segment-smoke'),('-pose-smoke','pose-smoke'),
            ('-segment','segment'),('-pose','pose'),('-segment-early','export'),
            ('-pose-early','export'),('-segment-final','export'),('-pose-final','export')]
    if reuse_freeze_call:
        plan['existing_freeze_call_id']=reuse_freeze_call
        for key in ('segment_smoke_job','pose_smoke_job','segment_job','pose_job'):
            plan[key]=plan[key].replace(job_id,original_job)
        profiles=[('', 'watch')]
    for suffix,profile in profiles:
        budget=reserve(ledger,job_id+suffix,profile,deadline_utc=deadline_utc)
    # Persist a deployed FunctionCall. Its lifetime does not depend on this client.
    function=modal.Function.from_name('rc-modular-perception-training-v0','durable_v0')
    call=function.spawn(plan,budget)
    result=dict(function_call_id=call.object_id,plan=plan,budget=budget)
    save(ROOT/'.local/mod-training-v0'/job_id/'handle.json',result)
    print(json.dumps(result,allow_nan=False))


@app.function(image=cpu_image,cpu=(1,1),memory=(2048,2048),
              volumes={'/data':volume},timeout=10800,startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2)
def durable_pose_recovery(plan: dict, budget: dict):
    state_path=safe_data('/data/training-watchers/'+plan['watch_id']+'/state.json')
    state=dict(plan=plan,budget=budget,handles={},completed={},status='POSE_SMOKE_RUNNING')
    def report():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        save(state_path,state);volume.commit()
    try:
        smoke=pose_smoke.spawn(plan['smoke_dataset'],plan['smoke_job'],plan['deadline_utc'])
        state['handles']['pose_smoke']=smoke.object_id;report()
        state['completed']['pose_smoke']=smoke.get();state['status']='WAITING_PRODUCTION_FREEZE';report()
        state['completed']['dataset_freeze']=modal.FunctionCall.from_id(plan['freeze_call_id']).get()
        training=pose.spawn(plan['dataset'],plan['job_id'],'/data/training/'+plan['smoke_job'],'',plan['deadline_utc'])
        state['handles']['pose']=training.object_id;state['status']='TRAINING';report()
        early=None
        while True:
            volume.reload()
            root=safe_data('/data/training/'+plan['job_id'])
            history=root/'epoch_metrics.jsonl'
            if early is None and history.exists():
                rows=[json.loads(row) for row in history.read_text().splitlines()]
                valid=[row for row in rows if not row['nonfinite_metrics']]
                if valid:
                    early=export_epoch.spawn(plan['job_id'],plan['dataset'],'pose',valid[0]['epoch'])
                    state['handles']['pose_early_export']=early.object_id;report()
            try:result=training.get(timeout=0)
            except TimeoutError:
                time.sleep(10);continue
            state['completed']['pose']=result;break
        final=export_onnx.spawn('/data/training/'+plan['job_id']+'/weights/best.pt',
            plan['dataset'],plan['job_id']+'-final-onnx','pose')
        state['handles']['pose_final_export']=final.object_id;state['status']='EXPORTING';report()
        if early:
            try:state['completed']['pose_early_export']=early.get()
            except BaseException as error:state['early_export_error']=repr(error)
        state['completed']['pose_final_export']=final.get()
        state['status']='COMPLETE_REQUIRE_HARNESS';report();return state
    except BaseException as error:
        state['status']='FAILED';state['error']=repr(error);report();raise


@app.local_entrypoint()
def recover_pose(watch_id: str='v0-pose-recovery-20261129c',deadline_utc: str='2026-11-29T05:00:00Z'):
    ledger=str(ROOT/'.local/mod-training-v0/budget.json')
    budget=reserve(ledger,watch_id,'watch',deadline_utc=deadline_utc)
    budget=reserve(ledger,watch_id+'-smoke','pose-smoke',deadline_utc=deadline_utc)
    plan=dict(watch_id=watch_id,deadline_utc=deadline_utc,
        smoke_dataset='/data/datasets/labels-corrected-wave-20261129a-v0-smoke300a',
        dataset='/data/datasets/labels-corrected-wave-20261129a-v0-3000a',
        smoke_job=watch_id+'-smoke',job_id='v0-20261129a-pose',
        freeze_call_id='fc-01M8JED21SQHQ0Q8K78CJH3QGX')
    call=modal.Function.from_name('rc-modular-perception-training-v0','durable_pose_recovery').spawn(plan,budget)
    receipt=dict(function_call_id=call.object_id,plan=plan,budget=budget)
    save(ROOT/'.local/mod-training-v0'/watch_id/'handle.json',receipt)
    print(json.dumps(receipt,allow_nan=False))


@app.function(image=cpu_image,cpu=(1,1),memory=(2048,2048),
              volumes={'/data':volume},timeout=10800,startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2)
def durable_segment_recovery(plan: dict, budget: dict):
    state_path=safe_data('/data/training-watchers/'+plan['watch_id']+'/state.json')
    state=dict(plan=plan,budget=budget,handles={},completed={},status='SEGMENT_SMOKE_RUNNING')
    def report():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        save(state_path,state);volume.commit()
    try:
        smoke=segment_smoke.spawn(plan['smoke_dataset'],plan['smoke_job'],plan['deadline_utc'])
        state['handles']['segment_smoke']=smoke.object_id;report()
        state['completed']['segment_smoke']=smoke.get();state['status']='WAITING_PRODUCTION_FREEZE';report()
        state['completed']['dataset_freeze']=modal.FunctionCall.from_id(plan['freeze_call_id']).get()
        training=segment.spawn(plan['dataset'],plan['job_id'],'/data/training/'+plan['smoke_job'],'',plan['deadline_utc'])
        state['handles']['segment']=training.object_id;state['status']='TRAINING';report()
        early=None
        while True:
            volume.reload()
            root=safe_data('/data/training/'+plan['job_id'])
            history=root/'epoch_metrics.jsonl'
            if early is None and history.exists():
                rows=[json.loads(row) for row in history.read_text().splitlines()]
                valid=[row for row in rows if not row['nonfinite_metrics']]
                if valid:
                    early=export_epoch.spawn(plan['job_id'],plan['dataset'],'segment',valid[0]['epoch'])
                    state['handles']['segment_early_export']=early.object_id;report()
            try:result=training.get(timeout=0)
            except TimeoutError:
                time.sleep(10);continue
            state['completed']['segment']=result;break
        final=export_onnx.spawn('/data/training/'+plan['job_id']+'/weights/best.pt',
            plan['dataset'],plan['job_id']+'-final-onnx','segment')
        state['handles']['segment_final_export']=final.object_id;state['status']='EXPORTING';report()
        if early:
            try:state['completed']['segment_early_export']=early.get()
            except BaseException as error:state['early_export_error']=repr(error)
        state['completed']['segment_final_export']=final.get()
        state['status']='COMPLETE_REQUIRE_HARNESS';report();return state
    except BaseException as error:
        state['status']='FAILED';state['error']=repr(error);report();raise


@app.local_entrypoint()
def recover_segment(watch_id: str="v0-segment-recovery-20261129c",deadline_utc: str="2026-11-29T05:00:00Z"):
    ledger=str(ROOT/".local/mod-training-v0/budget.json")
    budget=reserve(ledger,watch_id,"watch",deadline_utc=deadline_utc)
    budget=reserve(ledger,watch_id+"-smoke","segment-smoke",deadline_utc=deadline_utc)
    plan=dict(watch_id=watch_id,deadline_utc=deadline_utc,
        smoke_dataset="/data/datasets/labels-corrected-wave-20261129a-v0-smoke300a",
        dataset="/data/datasets/labels-corrected-wave-20261129a-v0-3000a",
        smoke_job=watch_id+"-smoke",job_id="v0-20261129a-segment",
        freeze_call_id="fc-01M8JED21SQHQ0Q8K78CJH3QGX")
    call=modal.Function.from_name("rc-modular-perception-training-v0","durable_segment_recovery").spawn(plan,budget)
    receipt=dict(function_call_id=call.object_id,plan=plan,budget=budget)
    save(ROOT/".local/mod-training-v0"/watch_id/"handle.json",receipt)
    print(json.dumps(receipt,allow_nan=False))
