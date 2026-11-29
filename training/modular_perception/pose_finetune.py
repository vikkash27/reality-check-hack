"""Bounded physical-support fine-tune from an explicitly trained A10G checkpoint.

Called by B after admission; no provisioning, model downloads or scratch fallback.
"""
from pathlib import Path
from hashlib import sha256
import json
import os
import shutil
import time

from .pose_transfer import build_transfer


def latest_immutable(source):
    """Use completed immutable epoch bytes matching the training journal hash."""
    source = Path(source)
    rows = [json.loads(line) for line in (source/'epoch_metrics.jsonl').read_text().splitlines() if line]
    for row in sorted(rows, key=lambda r:r['epoch'], reverse=True):
        checkpoint = source/'weights'/f"epoch{row['epoch']-1}.pt"
        if checkpoint.exists():
            digest = sha256(checkpoint.read_bytes()).hexdigest()
            if digest == row['checkpoint_sha256']:
                return dict(path=str(checkpoint),sha256=digest,epoch=row['epoch'],metrics=row,
                            selected_at_unix=time.time())
    raise RuntimeError('No immutable completed checkpoint matches predecessor journal; no scratch fallback')


def validate_config(config):
    if config.get('job_id') != 'support-pose-v1-expanded-ft-a10-20261129a':
        raise ValueError('Use the reserved unique fine-tune job ID')
    if config.get('admission_owner') != '01a2251b-7ca9-73c3-ad5d-f86c77297864':
        raise ValueError('Sole integration owner must admit dispatch')
    if config.get('budget_reserved_usd',0) < 10 or config.get('budget_reserved_usd',0) > 12.5848:
        raise ValueError('Requires bounded reservation within remaining V0 allocation')
    if len(config.get('release_sha256','')) != 64:
        raise ValueError('Pin the immutable APPROVED release before requesting GPU')
    if config.get('epochs',30) != 30 or config.get('batch',16) != 16:
        raise ValueError('Changed training shape requires explicit new bounded config')
    return config


def run(config, *, commit):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from .compact_pose_staging import stage_compact
    validate_config(config)
    if ultralytics.__version__ != '8.4.216':raise RuntimeError('Ultralytics version mismatch')
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).total_memory < 12*2**30:
        raise RuntimeError('Admitted job requires exactly one eligible GPU with at least12GiB')
    output = Path('/models/training')/config['job_id']
    if output.exists():raise FileExistsError('Immutable job already exists; inspect exact checkpoint before recovery')
    output.mkdir(parents=True)
    started=time.monotonic()
    def save(name,row):
        temp=output/(name+'.partial');temp.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n');temp.replace(output/name)
    predecessor=latest_immutable(config['predecessor_output'])
    save('predecessor.json',predecessor);save('dispatch_config.json',config);commit()
    dataset=Path('/tmp')/config['job_id']
    staging=stage_compact(config['release_path'],dataset,config['parent_map_path'],
                          expected_release_sha256=config['release_sha256'],workers=8)
    contract=dataset/'model_data_contract.json'
    transfer=build_transfer(predecessor['path'],output/'transferred-initial.pt',
                           expected_sha256=predecessor['sha256'],contract_path=contract)
    save('staging.json',staging);shutil.copyfile(contract,output/'model_data_contract.json');commit()
    model=YOLO(str(output/'transferred-initial.pt'),task='pose')
    epoch_started=[time.monotonic()]
    def begin(trainer):epoch_started[0]=time.monotonic()
    def saved(trainer):
        checkpoint=Path(trainer.last)
        shutil.copyfile(checkpoint,output/'weights/resume.pt')
        row=dict(epoch=int(trainer.epoch)+1,epoch_seconds=time.monotonic()-epoch_started[0],
                 elapsed_seconds=time.monotonic()-started,
                 metrics={k:float(v) for k,v in trainer.metrics.items()},
                 training_losses={k:float(v) for k,v in trainer.tloss.items()},
                 checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                 predecessor_sha256=predecessor['sha256'],release_sha256=config['release_sha256'],
                 index_sha256=staging['index_sha256'],counts=staging['counts'])
        with (output/'epoch_metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
        save('metrics.json',row);commit();print(json.dumps(dict(event='support_finetune_epoch',**row)),flush=True)
    model.add_callback('on_train_epoch_start',begin)
    model.add_callback('on_model_save',saved)
    # Reserve15min for source staging, transfer and final export within1h provider.
    # Native trainer time limit exits after the current epoch and preserves checkpoints.
    remaining=max(60.,2700.-(time.monotonic()-started))
    model.train(data=str(dataset/'pose/data.yaml'),epochs=30,imgsz=640,batch=16,device='0',workers=8,
                project=str(output.parent),name=output.name,exist_ok=True,save=True,save_period=1,
                val=True,plots=False,seed=2711,deterministic=True,cache=False,amp=True,
                optimizer='AdamW',lr0=.001,lrf=.1,warmup_epochs=1.,patience=6,
                cos_lr=True,close_mosaic=0,fliplr=0.,flipud=0.,degrees=0.,time=remaining/3600)
    save('completed.json',dict(status='TRAINED',release_sha256=config['release_sha256'],
                              predecessor=predecessor,elapsed_seconds=time.monotonic()-started,
                              last_metrics=json.loads((output/'metrics.json').read_text())))
    commit()
    # Class-aware ONNX metadata is exported alongside the exact trained checkpoint.
    export=output/'export';export.mkdir()
    shutil.copyfile(output/'weights/best.pt',export/'model.pt')
    torch.set_num_threads(2)
    fitted=YOLO(str(export/'model.pt'),task='pose')
    onnx=Path(fitted.export(format='onnx',imgsz=640,batch=1,dynamic=False,opset=17,
                           device='cpu',simplify=False,half=False))
    descriptor=json.loads(contract.read_text())|dict(checkpoint_sha256=sha256((export/'model.pt').read_bytes()).hexdigest(),
               onnx_sha256=sha256(onnx.read_bytes()).hexdigest(),predecessor=predecessor,
               raw_layout='4 box +4 class +18*(x,y,confidence)',nms='external,class-aware',
               promotion='sensor-only; pending parent held-out runtime gate')
    (export/'export.json').write_text(json.dumps(descriptor,indent=2)+'\n');commit()
    return dict(status='TRAINED',job_id=config['job_id'],output=str(output),predecessor=predecessor,
                release_sha256=config['release_sha256'])
