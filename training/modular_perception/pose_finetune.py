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

RECOVERY_JOB = "support-pose-v1-expanded-ft-h100-20261129b"
RECOVERY_QUEUE = "rc-support-pose-v1-h100-recovery-admission"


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


def checkpoint_pin(row):
    return {key: row[key] for key in ("path", "sha256", "epoch")}


def read_pinned_checkpoint(config):
    pin = config["checkpoint_pin"]
    root = Path(config["predecessor_output"])
    rows = [
        json.loads(line)
        for line in (root / "epoch_metrics.jsonl").read_text().splitlines()
        if line
    ]
    source = root / "weights" / f"epoch{pin['epoch'] - 1}.pt"
    if Path(pin["path"]) != source or sha256(source.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError("Preflight checkpoint path or bytes changed")
    row = next(
        (row for row in rows if row["epoch"] == pin["epoch"]
         and row["checkpoint_sha256"] == pin["sha256"]),
        None,
    )
    if row is None:
        raise ValueError("Preflight checkpoint is no longer present in the immutable epoch journal")
    return {**pin, "metrics": row}


def validate_config(config, *, require_preflight=True):
    if config.get("job_id") != RECOVERY_JOB or config.get("admission_queue_name") != RECOVERY_QUEUE:
        raise ValueError("Use the corrected job identity and its dedicated recovery queue")
    if config.get("admission_owner") != "01a2251b-7ca9-73c3-ad5d-f86c77297864":
        raise ValueError("Sole integration owner must admit dispatch")
    if config.get("budget_reserved_usd") != 10 or config.get("gpu_type") != "H100":
        raise ValueError("Recovery requires the existing $10 reservation and one explicit H100")
    if len(config.get("release_sha256", "")) != 64:
        raise ValueError("Pin the immutable APPROVED release before requesting GPU")
    if config.get("epochs", 30) != 30 or config.get("batch", 16) != 16:
        raise ValueError("Changed training shape requires explicit new bounded config")
    if require_preflight:
        pin = config.get("checkpoint_pin", {})
        if (
            not config.get("preflight_call_id", "").startswith("fc-")
            or type(pin.get("epoch")) is not int
            or pin["epoch"] < 1
            or not isinstance(pin.get("path"), str)
            or len(pin.get("sha256", "")) != 64
        ):
            raise ValueError("A successful runtime preflight and exact checkpoint pin are required")
    return config


def preflight(config):
    """Exercise the real image, mounts, source bytes and transfer with CPU only."""
    import tempfile
    import torch
    from PIL import Image
    from ultralytics import YOLO, __version__ as ultralytics_version

    from .compact_pose_staging import stage_compact

    validate_config(config, require_preflight=False)
    if torch.cuda.is_available() or ultralytics_version != "8.4.216":
        raise RuntimeError("Wrong runtime for the CPU-only pose preflight")
    torch.set_num_threads(2)
    predecessor = latest_immutable(config["predecessor_output"])
    with tempfile.TemporaryDirectory(prefix="pose-v1-preflight-", dir="/tmp") as directory:
        root = Path(directory)
        dataset = root / "dataset"
        staged = stage_compact(
            config["release_path"], dataset, config["parent_map_path"],
            expected_release_sha256=config["release_sha256"], workers=16,
            progress=lambda event: print(json.dumps(event), flush=True),
        )
        expected_counts = {"train": 3600, "val": 1200}
        if (staged["counts"] != expected_counts or staged["verified_images"] != 4800
                or staged["verified_labels"] != 4800):
            raise RuntimeError("Preflight did not stage all certified RGB and label pairs")
        transferred = root / "transferred-initial.pt"
        build_transfer(
            predecessor["path"], transferred, expected_sha256=predecessor["sha256"],
            contract_path=dataset / "model_data_contract.json",
        )
        model = YOLO(str(transferred), task="pose").model.eval()
        sample = min((dataset / "pose/images/train").glob("*.png"))
        import numpy as np

        with Image.open(sample) as rgb:
            rgb = rgb.convert("RGB")
            canvas = Image.new("RGB", (640, 640), (114, 114, 114))
            canvas.paste(rgb, (0, (640 - rgb.height) // 2))
            tensor = torch.from_numpy(np.array(canvas)).permute(2, 0, 1)[None].float() / 255
        with torch.inference_mode():
            output = model(tensor)[0]
        if list(output.shape) != [1, 62, 8400] or not torch.isfinite(output).all():
            raise RuntimeError(f"Unexpected expanded pose output: {list(output.shape)}")
        receipt = {
            "status": "PASS", "job_id": config["job_id"], "device": "cpu",
            "checkpoint_pin": checkpoint_pin(predecessor),
            "release_sha256": config["release_sha256"], "staging": staged,
            "forward_shape": list(output.shape), "sample_sha256": sha256(sample.read_bytes()).hexdigest(),
            "torch": torch.__version__, "ultralytics": ultralytics_version,
        }
        print(json.dumps({"event": "support_pose_preflight", **receipt}), flush=True)
    return receipt


def run(config, *, commit, hardware):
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
    predecessor=read_pinned_checkpoint(config)
    save('device.json',hardware);save('predecessor.json',predecessor);save('dispatch_config.json',config);commit()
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
