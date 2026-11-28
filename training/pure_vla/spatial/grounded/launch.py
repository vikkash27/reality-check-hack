"""Train a single direct localized policy, requiring a pinned team-volume label sidecar."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import uuid
import modal
from ..broader.launch import EXTRA, EXTRA_SHA, ORIGINAL, MEMBERSHIP
from ..launch_fit import lines
from ...launch import IMAGE, VOLUME


def run(args):
    volume=modal.Volume.from_name(VOLUME,environment_name="main")
    labels=b"".join(volume.read_file(args.labels))
    manifest=json.loads(labels)
    if sha256(labels).hexdigest()!=args.labels_sha or not manifest["records"]:
        raise ValueError("Grounding label stage is absent or changed")
    name="grounded-offset-"+uuid.uuid4().hex[:10]
    remote="runs/"+name+"/trained"
    app=modal.App(name)
    source=Path(__file__).resolve().parents[2]
    image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
    files=("__init__.py","model.py","spatial/__init__.py","spatial/model.py","spatial/fit.py",
           "spatial/broader/__init__.py","spatial/broader/fit.py","spatial/broader/future.py",
           "spatial/grounded/__init__.py","spatial/grounded/fit.py","spatial/grounded/model.py","spatial/grounded/labels.py")
    sources={}
    for rel in files:
        image=image.add_local_file(source/rel,"/team/training/pure_vla/"+rel)
        sources[rel]=sha256((source/rel).read_bytes()).hexdigest()
    args.out.mkdir(parents=True,exist_ok=False)
    with modal.enable_output(),app.run(environment_name="main"):
        begin=time.monotonic()
        box=modal.Sandbox.create("sleep","1500",app=app,image=image,gpu="B200",cpu=4,memory=24576,
                                 volumes={"/volume":volume},timeout=1500,block_network=True,
                                 env={"PYTHONPATH":"/team","PYTHONDONTWRITEBYTECODE":"1"})
        rec=dict(app=app.app_id,sandbox=box.object_id,volume=VOLUME,remote=remote,image=IMAGE,
                 requested_gpu="B200",labels=args.labels,labels_sha256=args.labels_sha,
                 original=ORIGINAL,membership=MEMBERSHIP,expansion=EXTRA,expansion_sha256=EXTRA_SHA,
                 sources=sources,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
        (args.out/"launch.json").write_text(json.dumps(rec,indent=2))
        print("LAUNCH",json.dumps(rec),flush=True)
        try:
            cmd=["/opt/venv/bin/python","-u","-m","training.pure_vla.spatial.grounded.fit"]
            cmd+=["/volume/"+s for s in (ORIGINAL,MEMBERSHIP,EXTRA,args.labels,remote)]
            proc=box.exec(*cmd,"--extra-sha",EXTRA_SHA,"--labels-sha",args.labels_sha,timeout=1400)
            with (args.out/"stdout.log").open("w") as log:
                for line in lines(proc.stdout):
                    log.write(line)
                    log.flush()
                    print(line,end="",flush=True)
                    if line.startswith("CHECKPOINT "):
                        ck=json.loads(line.partition(" ")[2])
                        result=box.filesystem.read_bytes("/volume/"+remote+"/"+ck["file"])
                        if sha256(result).hexdigest()!=ck["sha256"]:
                            raise ValueError("Transport checksum failed")
                        dest=args.out/ck["file"]
                        tmp=dest.with_suffix(".tmp")
                        tmp.write_bytes(result)
                        tmp.replace(dest)
            code=proc.wait()
            (args.out/"stderr.log").write_text(proc.stderr.read())
            if code:
                raise RuntimeError((args.out/"stderr.log").read_text())
            blob=box.filesystem.read_bytes("/volume/"+remote+"/report.json")
            tmp=args.out/"report.tmp"
            tmp.write_bytes(blob)
            tmp.replace(args.out/"report.json")
            rec["wall_s"]=time.monotonic()-begin
            (args.out/"launch.json").write_text(json.dumps(rec,indent=2))
        finally:
            box.terminate()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("labels")
    p.add_argument("labels_sha")
    p.add_argument("out",type=Path)
    run(p.parse_args())
