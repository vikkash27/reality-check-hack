"""Separate bounded pose fine-tune app. Never deploy over B's live training app."""
from pathlib import Path
import sys
import modal

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))


app=modal.App('rc-support-pose-finetune-v1')
data=modal.Volume.from_name('rc-data',create_if_missing=False)
models=modal.Volume.from_name('rc-perception-models',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.11')
       .pip_install('numpy==2.2.6','pillow==11.3.0')
       .env({'PYTHONPATH':'/app','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
             'WANDB_DISABLED':'true','YOLO_CONFIG_DIR':'/tmp/ultralytics'})
       .apt_install('libgl1','libglib2.0-0')
       .pip_install('torch==2.9.1','torchvision==0.24.1',index_url='https://download.pytorch.org/whl/cu128')
       .pip_install('ultralytics==8.4.216','opencv-python-headless==4.13.0.92')
       .pip_install('onnx==1.19.1','onnxruntime==1.23.2')
       .run_commands("python -c 'from ultralytics.utils.checks import check_font; check_font(\"Arial.ttf\")'")
       .add_local_dir(ROOT/'training/modular_perception','/app/training/modular_perception',ignore=['__pycache__'])
       .add_local_file(ROOT/'docs/team/modular/lanes/V0/evidence/parent-split-certified68400-val2520-v1.json','/app/parent_split.json'))
support=modal.Volume.from_name('rc-pose-support-v1',create_if_missing=False)
mounts={'/data':data.with_mount_options(read_only=True),'/pose-data':support.with_mount_options(read_only=True),'/models':models}

@app.function(image=image,gpu=['H100','A10G','L4'],cpu=(16,16),memory=(65536,65536),volumes=mounts,
              timeout=3600,startup_timeout=900,retries=0,max_containers=1,scaledown_window=2)
def train_support_pose_v1(config):
    from training.modular_perception.pose_dispatch import execute_gpu
    return execute_gpu(config,models)

@app.function(image=image,cpu=(.125,.125),memory=(1024,1024),volumes=mounts,
              timeout=10800,startup_timeout=900,retries=0,max_containers=1,scaledown_window=2)
def dispatch_support_pose_v1(config):
    from training.modular_perception.pose_dispatch import dispatch
    return dispatch(config,models,support)
