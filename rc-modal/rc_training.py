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
from training.modular_perception.launch import PROFILES, reserve, reservation, artifact_path, reserve_runtime_extension

app = modal.App('rc-modular-perception-training-b')
volume = modal.Volume.from_name('rc-data', create_if_missing=False)
model_volume=modal.Volume.from_name('rc-perception-models',create_if_missing=True)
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
production_image=mounted(gpu_runtime.run_commands("cd /opt/weights && python -c \"from ultralytics import YOLO; YOLO('yolo11n-seg.pt'); YOLO('yolo11n-pose.pt')\"").pip_install('onnx==1.19.1','onnxruntime==1.23.2')).add_local_file('/Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/evidence/production-approval-certified456-20261129T0139.json','/app/production_approval.json')


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def commit_epoch():
    for attempt in range(13):
        try:
            model_volume.commit();return
        except Exception as error:
            print(json.dumps(dict(event='volume_commit_retry',attempt=attempt,error=repr(error))),flush=True)
            if attempt==12:raise
            time.sleep(5)




def prepare_local(job_id):
    from training.modular_perception.image_index import build_index
    from training.modular_perception.ssd import stage,scan_and_cache
    root=Path('/models').resolve();output=root/'training'/job_id;output.mkdir(parents=True,exist_ok=True)
    local=Path('/tmp/rc-ssd-active2520-9fbdeafd07f2')
    if not (local/'READY').exists():
        if local.exists():
            import shutil
            shutil.rmtree(local)
        build_index('/app/production_approval.json',local,fast=False)
        result=stage(local,workers=32)
        report=scan_and_cache(local,('segment','pose'),root/'label-caches',output/'local-scan.json')
        save(output/'ssd-staging.json',result);commit_epoch();(local/'READY').write_text('complete')
    return local,root,output


def describe(job_id):
    import torch,threading
    gpu=torch.cuda.get_device_name(0);memory=torch.cuda.get_device_properties(0).total_memory/2**30
    print(json.dumps(dict(event='allocated_gpu',job_id=job_id,gpu=gpu,count=torch.cuda.device_count(),gib=memory,local_staging=True)),flush=True)
    if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one allocated GPU required')
    threading.Thread(target=lambda:(time.sleep(21540),os._exit(124)),daemon=True).start()
    return memory


@app.function(image=production_image,gpu='H100',cpu=(16,16),memory=(65536,65536),
              volumes={'/data':volume.with_mount_options(read_only=True),'/models':model_volume},
              timeout=21600,startup_timeout=900,retries=0,max_containers=1,scaledown_window=2)
def train_main_segment(job_id: str):
    from training.modular_perception.worker import run
    memory=describe(job_id);local,root,output=prepare_local(job_id)
    return run(dict(job_id=job_id,kind='segment',family='s',epochs=16,batch=64 if memory>50 else 16,
                    memory_fraction=.85,workers=12,dataset=str(local),output=str(output)))


def shared_workers(pose_job_id,fast_job_id):
    import subprocess,threading
    from training.modular_perception.ssd import make_fast,scan_and_cache
    memory=describe(pose_job_id);local,root,output=prepare_local(pose_job_id)
    fast=Path('/tmp/rc-ssd-fast-active2520-9fbdeafd07f2')
    if fast.exists():
        import shutil;shutil.rmtree(fast)
    make_fast(local,fast)
    fast_output=root/'training'/fast_job_id;fast_output.mkdir(parents=True,exist_ok=True)
    scan_and_cache(fast,('segment',),root/'label-caches',fast_output/'local-scan.json');commit_epoch()
    configs=[dict(job_id=pose_job_id,kind='pose',family='s',epochs=16,batch=64 if memory>50 else 16,
                  memory_fraction=.65,workers=8,dataset=str(local),output=str(output)),
             dict(job_id=fast_job_id,kind='segment',family='n',epochs=8,batch=16 if memory>50 else 4,
                  memory_fraction=.25,workers=4,dataset=str(fast),output=str(fast_output))]
    processes=[]
    def relay(process,path,prefix):
        with path.open('a') as stream:
            for line in process.stdout:
                stream.write(line);stream.flush();print(prefix+' '+line.rstrip(),flush=True)
    for config in configs:
        config_file=Path('/tmp')/(config['job_id']+'.json');config_file.write_text(json.dumps(config))
        process=subprocess.Popen([sys.executable,'-m','training.modular_perception.worker',str(config_file)],
                 env=dict(os.environ,PYTHONPATH='/pkg:/app',OMP_NUM_THREADS='1'),stdout=subprocess.PIPE,
                 stderr=subprocess.STDOUT,text=True,bufsize=1)
        threading.Thread(target=relay,args=(process,Path(config['output'])/'train.log',config['kind']),daemon=True).start()
        processes.append((config,process))
    statuses={config['job_id']:process.wait() for config,process in processes}
    commit_epoch()
    if any(statuses.values()):raise RuntimeError('Shared training child failure: '+json.dumps(statuses))
    return statuses


@app.function(image=production_image,gpu='H100',cpu=(16,16),memory=(65536,65536),
              volumes={'/data':volume.with_mount_options(read_only=True),'/models':model_volume},
              timeout=21600,startup_timeout=900,retries=0,max_containers=1,scaledown_window=2)
def train_pose_and_fast(pose_job_id: str,fast_job_id: str):return shared_workers(pose_job_id,fast_job_id)


@app.function(image=production_image,gpu='L4',cpu=(16,16),memory=(65536,65536),
              volumes={'/data':volume.with_mount_options(read_only=True),'/models':model_volume},
              timeout=21600,startup_timeout=900,retries=0,max_containers=1,scaledown_window=2)
def train_pose_and_fast_l4(pose_job_id: str,fast_job_id: str):return shared_workers(pose_job_id,fast_job_id)
