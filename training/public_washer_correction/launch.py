"""Upload a verified CPU-prepared panel, reuse matching maps, run exactly one capped sandbox."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid

IMAGE = "im-ypxdxNEgVqM5f7tGNsxSaT"
BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
HERE = Path(__file__).resolve().parent


def prepare(args):
    from .fit import admission, digest
    root=args.root
    stage=root/"gpu-input"
    stage.mkdir()
    rgb=stage/"rgb"
    rgb.mkdir()
    record=admission(root,args.pilot,args.curriculum)
    (stage/"admission.json").write_text(json.dumps(record,indent=2))
    for frame in sorted((root/"scripted").glob("*/wrist.jpg")):
        target=rgb/(digest(frame)+".jpg")
        if not target.exists():
            shutil.copyfile(frame,target)
    maps=stage/"maps"
    maps.mkdir()
    reuse=[]
    if args.cache:
        if json.loads((args.cache/"complete.json").read_text())["base"]!=BASE:
            raise ValueError("existing cache base differs")
        for p in rgb.iterdir():
            old=args.cache/(p.stem+".npy")
            if old.exists():
                shutil.copy(old,maps/old.name)
                reuse.append(p.stem)
    for name in ("config.json","calibration.npz"):
        shutil.copy(args.pilot/"weights"/name,stage/name)
    shutil.copyfile(root/"online-replay.jsonl.gz",stage/"online-replay.jsonl.gz")
    shutil.copytree(args.classical,stage/"classical",ignore=shutil.ignore_patterns("__pycache__",".git"))
    code=stage/"training/public_washer_correction"
    code.mkdir(parents=True)
    for name in ("controller.py","fit.py","gpu.py","head.py","online.py","protocol.json"):
        shutil.copyfile(HERE/name,code/name)
    (stage/"training/__init__.py").touch()
    with tarfile.open(root/"input.tar.gz","x:gz") as tar:
        tar.add(stage,arcname="input")
    receipt=dict(unique_frames=len(list(rgb.iterdir())),reused=reuse,
                 source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 input_sha256=digest(root/"input.tar.gz"),image=IMAGE,timeout_s=240)
    (root/"prepared.json").write_text(json.dumps(receipt,indent=2))


def launch(root):
    import modal
    receipt=json.loads((root/"prepared.json").read_text())
    path=root/"allocation.json"
    with path.open("x") as f:
        json.dump(receipt,f)
    name="washer-offset-"+uuid.uuid4().hex[:12]
    volume=modal.Volume.from_name("reality-check-flux3-pilot",environment_name="main")
    remote="runs/"+name
    with volume.batch_upload() as upload:
        upload.put_file(root/"input.tar.gz",remote+"/input.tar.gz")
    with modal.App(name).run(environment_name="main") as app:
        image=modal.Image.from_id(IMAGE)
        cmd=f"mkdir -p /scratch && tar xzf /flux/{remote}/input.tar.gz -C /scratch && cd /scratch/input && exec /opt/venv/bin/python -u -m training.public_washer_correction.gpu /scratch/input /flux/{remote}/results.tar.gz"
        sb=modal.Sandbox.create("bash","-c",cmd,image=image,app=app,gpu="RTX-PRO-6000",timeout=240,
            cpu=2,memory=32768,block_network=True,volumes={"/flux":volume},
            env={"PYTHONPATH":"/scratch/input:/scratch/input/classical:/team","F3_NATTEN_BACKEND":"flex-fna",
                 "OMP_NUM_THREADS":"2","HF_HUB_OFFLINE":"1"})
        receipt.update(app=app.app_id,sandbox=sb.object_id,remote=remote)
        path.write_text(json.dumps(receipt,indent=2))
        print(sb.object_id,flush=True)
        try:
            sb.wait(raise_on_termination=False)
            receipt["exit"]=sb.returncode
            (root/"gpu.stdout").write_text(sb.stdout.read())
            (root/"gpu.stderr").write_text(sb.stderr.read())
        finally:
            sb.terminate()
            path.write_text(json.dumps(receipt,indent=2))
    if receipt["exit"]:
        raise RuntimeError("see gpu.stderr")
    with (root/"results.tar.gz").open("xb") as out:
        volume.read_file_into_fileobj(remote+"/results.tar.gz",out)
    with tarfile.open(root/"results.tar.gz") as tar:
        tar.extractall(root,filter="data")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","launch"))
    for name in ("root","pilot","curriculum","classical","cache"):
        cli.add_argument("--"+name,type=Path,required=name=="root")
    args=cli.parse_args()
    prepare(args) if args.action=="prepare" else launch(args.root)
