"""B-owned production-only perception training; rc_modal.py stays A-owned.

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
import threading
from pathlib import Path
import subprocess
import sys
import time

import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from training.modular_perception.launch import PROFILES, reserve, reservation, artifact_path

app = modal.App('rc-modular-perception-training-b')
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


@app.function(image=cpu_image, cpu=(16, 16), memory=(16384, 16384),
              volumes={'/data': volume}, timeout=1800, retries=2, max_containers=1,
              scaledown_window=2)
def freeze_snapshot(approval: str, dataset: str):
    os.environ['OPENBLAS_NUM_THREADS']='1'
    from training.modular_perception.certify import freeze,verify_certificate
    if (safe_data(dataset)/'production_certificate.json').exists():
        return dict(certificate=verify_certificate(safe_data(dataset)),reused=True)
    started = time.monotonic()
    last_commit = [0.]
    def progress(row):
        row['elapsed_seconds']=time.monotonic()-started
        save(Path(str(safe_data(dataset))+'.freeze_progress.json'),row)
        print(json.dumps(row),flush=True)
        if time.monotonic()-last_commit[0]>5:
            volume.commit();last_commit[0]=time.monotonic()
    result = freeze(safe_data(approval), safe_data(dataset),workers=16,progress=progress)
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


def run_training(kind, dataset, job_id, smoke, smoke_output, resume, deadline_utc):
    from training.modular_perception.certify import verify_certificate, freeze_smoke_pilot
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
    training_source = sha256(Path('/app/training/modular_perception/train.py').read_bytes()).hexdigest()
    output = safe_data('/data/training/' + job_id)
    if not smoke:
        smoke_root = safe_data(smoke_output)
        gate = json.loads((smoke_root / 'wrapper_result.json').read_text())
        if gate['status'] != 'PASS' or gate['kind'] != kind or not gate['smoke']:
            raise ValueError('Real bounded smoke must pass before full training')
        if gate['snapshot_sha256'] != certificate['snapshot_sha256'] and not gate.get('pilot_smoke_only'):
            raise ValueError('Smoke used an unauthorized different immutable snapshot')
        if gate['training_source_sha256'] != training_source:
            raise ValueError('Training implementation changed after smoke; rerun the real smoke')
    if output.exists() and not resume:
        raise FileExistsError('Output exists; explicit resume or new immutable job ID required')
    output.mkdir(parents=True, exist_ok=True)
    world = 4 if kind == 'segment' else 1
    batch = (64 if kind == 'segment' else 32) if smoke else (256 if kind == 'segment' else 64)
    epochs = 1000 if smoke else (20 if kind == 'segment' else 30)
    weights = '/opt/weights/yolo11s-seg.pt' if kind == 'segment' else '/opt/weights/yolo11s-pose.pt'
    launcher = ([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                 '--nproc_per_node=4', '--max_restarts=0'] if world > 1 else [sys.executable])
    command = launcher + ['-m', 'training.modular_perception.train',
               '--dataset', str(dataset), '--output', str(output), '--kind', kind,
               '--weights', weights, '--epochs', str(epochs), '--batch', str(batch),
               '--imgsz', '640', '--device', '0,1,2,3' if world == 4 else '0',
               '--workers', '4' if world == 4 else '16', '--volume-name', 'rc-data']
    if smoke:
        command += ['--smoke-seconds', '120']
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
        bounded_command(command, configuration['timeout'] - 120)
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


def guarded_training(kind,dataset,job_id,smoke_output,resume,deadline_utc):
    # Independent of child timeouts and the six-hour Modal ceiling.
    done=threading.Event()
    def enforce():
        if not done.wait(5400):
            os._exit(124)  # terminate this container and every GPU process it owns
    thread=threading.Thread(target=enforce,name='budget-wall-stop',daemon=True)
    thread.start()
    try:
        return run_training(kind,dataset,job_id,False,smoke_output,resume,deadline_utc)
    finally:
        done.set()


@app.function(image=gpu_image, gpu='H100:4', cpu=(16, 16), memory=(131072, 131072),
              volumes={'/data': volume}, timeout=900, startup_timeout=900,
              retries=0, max_containers=1, scaledown_window=2)
def segment_smoke(dataset: str, job_id: str, deadline_utc: str):
    return run_training('segment', dataset, job_id, True, '', '', deadline_utc)


@app.function(image=gpu_image, gpu='H100', cpu=(16, 16), memory=(65536, 65536),
              volumes={'/data': volume}, timeout=900, startup_timeout=900,
              retries=0, max_containers=1, scaledown_window=2)
def pose_smoke(dataset: str, job_id: str, deadline_utc: str):
    return run_training('pose', dataset, job_id, True, '', '', deadline_utc)


@app.function(image=gpu_image, gpu='H100:4', cpu=(16, 16), memory=(131072, 131072),
              volumes={'/data': volume}, timeout=21600, startup_timeout=900,
              retries=0, max_containers=1, scaledown_window=2)
def segment(dataset: str, job_id: str, smoke_output: str, resume: str, deadline_utc: str):
    return guarded_training('segment',dataset,job_id,smoke_output,resume,deadline_utc)


@app.function(image=gpu_image, gpu='H100', cpu=(16, 16), memory=(65536, 65536),
              volumes={'/data': volume}, timeout=21600, startup_timeout=900,
              retries=0, max_containers=1, scaledown_window=2)
def pose(dataset: str, job_id: str, smoke_output: str, resume: str, deadline_utc: str):
    return guarded_training('pose',dataset,job_id,smoke_output,resume,deadline_utc)


@app.function(image=cpu_image, cpu=(1,1), memory=(2048,2048),
              volumes={'/data':volume}, timeout=10800,startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2)
def durable_watch(plan: dict, budget: dict):
    """Each kind proceeds on its own gate; independent detached freeze overlaps smokes."""
    state_path=safe_data('/data/training-watchers/'+plan['watch_id']+'/state.json')
    state=dict(status='WAITING_INDEPENDENT_GATES',plan=plan,budget=budget,handles={},
               kinds={kind:'WAITING' for kind in ('segment','pose')},completed={},
               started_at=datetime.now(timezone.utc).isoformat())
    calls={}
    dispatched={}
    started=time.monotonic()
    def report():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        save(state_path,state);volume.commit()
    try:
        report()
        while True:
            volume.reload()
            certificate=safe_data(plan['dataset'])/'production_certificate.json'
            state['immutable_production_ready']=certificate.exists()
            for kind,function in (('segment',segment),('pose',pose)):
                if state['kinds'][kind]!='WAITING':
                    continue
                root=safe_data(plan[kind+'_smoke'])
                failure=root/'wrapper_failure.json'
                gate=root/'wrapper_result.json'
                if failure.exists():
                    state['kinds'][kind]='BLOCKED_SMOKE'
                    state.setdefault('errors',{})[kind]=failure.read_text()
                    continue
                if not gate.exists() or not certificate.exists():
                    if time.monotonic()-started>1800:
                        state['kinds'][kind]='BLOCKED_30MIN_GATE_WAIT'
                    continue
                smoke=json.loads(gate.read_text())
                if smoke.get('status')!='PASS':
                    state['kinds'][kind]='BLOCKED_SMOKE_STATUS';continue
                remaining=(datetime.fromisoformat(plan['deadline_utc'].replace('Z','+00:00'))-
                           datetime.now(timezone.utc)).total_seconds()
                if remaining<5430:
                    state['kinds'][kind]='BLOCKED_DEADLINE';continue
                call=function.spawn(plan['dataset'],plan[kind+'_job'],str(root),'',plan['deadline_utc'])
                calls[kind]=call
                dispatched[kind]=time.monotonic()
                state['handles'][kind]=call.object_id
                state['kinds'][kind]='TRAINING'
                report()
            for name,call in list(calls.items()):
                try:
                    result=call.get(timeout=0)
                except TimeoutError:
                    if name in dispatched and time.monotonic()-dispatched[name]>5520:
                        call.cancel();del calls[name]
                        state['kinds'][name]='CANCELLED_LOCAL_WALL_BUDGET'
                        report()
                    continue
                except BaseException as error:
                    del calls[name]
                    kind=name.replace('_export','')
                    state['kinds'][kind]='FAILED'
                    state.setdefault('errors',{})[name]=repr(error)
                    report();continue
                del calls[name]
                state['completed'][name]=result
                kind=name.replace('_export','')
                if name.endswith('_export'):
                    state['kinds'][kind]='EXPORTED_REQUIRE_MATCHED_HARNESS'
                else:
                    checkpoint='/data/training/'+plan[kind+'_job']+'/weights/best.pt'
                    export=export_onnx.spawn(checkpoint,plan['dataset'],plan[kind+'_export'],kind)
                    calls[kind+'_export']=export
                    state['handles'][kind+'_export']=export.object_id
                    state['kinds'][kind]='EXPORTING_ONNX'
                report()
            active=any(value in ('WAITING','TRAINING','EXPORTING_ONNX') for value in state['kinds'].values())
            if not active:
                state['status']='FINISHED_INDEPENDENT_KINDS_REQUIRE_HARNESS'
                report();return state
            if datetime.now(timezone.utc)>=datetime.fromisoformat(plan['deadline_utc'].replace('Z','+00:00')):
                for call in calls.values():call.cancel()
                raise TimeoutError('Absolute durable watcher deadline reached')
            report();time.sleep(10)
    except BaseException as error:
        state['status']='FAILED_OR_BLOCKED';state['error']=repr(error)
        report();raise


@app.local_entrypoint()
def main(stage: str, dataset: str, job_id: str, deadline_utc: str, kind: str = 'segment',
         approval: str = '', smoke_output: str = '', resume: str = '',
         ledger: str = '', checkpoint: str = '',
         segment_smoke_output: str = '', pose_smoke_output: str = ''):
    if stage not in ('prepare', 'freeze', 'smoke', 'train', 'export', 'watch', 'inspect') or kind not in ('segment', 'pose'):
        raise ValueError('Use stage prepare/freeze/smoke/train and kind segment/pose')
    if not job_id or Path(job_id).name != job_id:
        raise ValueError('Use a unique simple job ID')
    ledger = ledger or str(ROOT / '.local/mod-training-b/budget.json')
    if stage == 'watch':
        # Reserve all possible downstream work before the manager receives authority.
        plan = dict(watch_id=job_id, dataset=dataset, approval=approval,deadline_utc=deadline_utc,
                    segment_smoke=segment_smoke_output, pose_smoke=pose_smoke_output,
                    segment_job=job_id+'-segment', pose_job=job_id+'-pose',
                    segment_export=job_id+'-segment-onnx',pose_export=job_id+'-pose-onnx')
        for suffix,profile in (('', 'watch'),('-freeze','freeze'),('-segment','segment'),
                               ('-pose','pose'),('-segment-onnx','export'),('-pose-onnx','export')):
            # The full plan deadline covers the manager's bounded wait plus downstream work.
            budget = reserve(ledger,job_id+suffix,profile,deadline_utc=deadline_utc)
        save(ROOT/'.local/mod-training-b'/job_id/'plan.json',dict(plan=plan,budget=budget))
        call = durable_watch.spawn(plan,budget)
        save(ROOT/'.local/mod-training-b'/job_id/'handle.json',dict(function_call_id=call.object_id,plan=plan))
        result = call.get()
        save(ROOT/'.local/mod-training-b'/job_id/'result.json',result)
        return
    profile = 'prepare' if stage == 'inspect' else stage if stage in ('prepare', 'freeze', 'export') else kind + ('-smoke' if stage == 'smoke' else '')
    reservation_ledger = reserve(ledger, job_id, profile, deadline_utc=deadline_utc)
    local_output = ROOT / '.local/mod-training-b' / job_id
    save(local_output / 'launch.json', dict(job_id=job_id, stage=stage, kind=kind,
         dataset=dataset, deadline_utc=deadline_utc, ledger=reservation_ledger,
         code_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()))
    if stage == 'inspect':
        result = inspect_checkpoint.remote(checkpoint,dataset,job_id)
    elif stage == 'export':
        result = export_onnx.remote(checkpoint, dataset, job_id, kind)
    elif stage == 'prepare':
        result = runtime_preflight.remote(job_id)
    elif stage == 'freeze':
        call = freeze_snapshot.spawn(approval,dataset)
        save(local_output/'handle.json',dict(function_call_id=call.object_id,dataset=dataset))
        print(json.dumps(dict(function_call_id=call.object_id,status='DETACHED',dataset=dataset)))
        return
    elif stage == 'smoke':
        result = (segment_smoke if kind == 'segment' else pose_smoke).remote(dataset, job_id, deadline_utc)
    else:
        result = (segment if kind == 'segment' else pose).remote(dataset, job_id, smoke_output, resume, deadline_utc)
    save(local_output / 'result.json', result)
    print(json.dumps(result, allow_nan=False))
