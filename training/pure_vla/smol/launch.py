"""One robot-pretrained fit on already-resident training data, with isolated outputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import uuid
import modal
from ..launch import VOLUME,IMAGE
from ..spatial.launch_fit import lines
from ..spatial.broader.launch import ORIGINAL,MEMBERSHIP,EXTRA,EXTRA_SHA

ROOT="pretrained/smolvla/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"


def main(args):
    volume=modal.Volume.from_name(VOLUME,environment_name="main")
    inventory=b"".join(volume.read_file(ROOT+"/inventory.json"))
    meta=json.loads(inventory)
    if meta["base"]["revision"]!=ROOT.rsplit("/",1)[-1] or meta["processor"]["revision"]!="4cde9d208e19519c36917aa170fffc7e381aa0ad":
        raise ValueError("Unexpected robot base or processor")
    for receipt in meta.values():
        if receipt["license"]!="apache-2.0":
            raise ValueError("Unexpected asset license")
    src=Path(__file__).resolve().parents[1]
    name="smolvla-ur-"+uuid.uuid4().hex[:10]
    remote="runs/"+name+"/trained"
    app=modal.App(name)
    image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
    sources={}
    for f in ("__init__.py","model.py","spatial/__init__.py","spatial/model.py","spatial/fit.py","spatial/broader/__init__.py",
              "spatial/broader/fit.py","spatial/broader/future.py","smol/__init__.py","smol/model.py","smol/fit.py"):
        image=image.add_local_file(src/f,"/team/training/pure_vla/"+f)
        sources[f]=sha256((src/f).read_bytes()).hexdigest()
    image=image.add_local_file(args.loader,"/team/training/pretrained_action/smol_base.py")
    args.out.mkdir(parents=True,exist_ok=False)
    with modal.enable_output(),app.run(environment_name="main"):
        start=time.monotonic()
        box=modal.Sandbox.create("sleep","7200",app=app,image=image,gpu=args.gpu,cpu=6,memory=49152,timeout=7200,
                                 block_network=True,volumes={"/data":volume},env={"PYTHONPATH":"/team",
                                 "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONDONTWRITEBYTECODE":"1"})
        receipt=dict(app=app.app_id,sandbox=box.object_id,volume=VOLUME,base=ROOT,base_inventory_sha256=sha256(inventory).hexdigest(),
                     data=dict(original=ORIGINAL,extra=EXTRA,extra_sha256=EXTRA_SHA,membership=MEMBERSHIP),
                     original_weight_sha256=meta["base"]["files"]["model.safetensors"]["sha256"],
                     remote=remote,image=IMAGE,requested_gpu=args.gpu,network=False,sources=sources,
                     loader_sha256=sha256(args.loader.read_bytes()).hexdigest(),
                     commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
        (args.out/"launch.json").write_text(json.dumps(receipt,indent=2))
        print("LAUNCH",json.dumps(receipt),flush=True)
        try:
            proc=box.exec("/opt/venv/bin/python","-u","-m","training.pure_vla.smol.fit",
                          *["/data/"+s for s in (ORIGINAL,MEMBERSHIP,EXTRA,ROOT,remote)],
                          "--extra-sha",EXTRA_SHA,timeout=7000)
            with (args.out/"stdout.log").open("w") as log:
                for line in lines(proc.stdout):
                    log.write(line);log.flush()
                    print(line,end="",flush=True)
            code=proc.wait()
            (args.out/"stderr.log").write_text(proc.stderr.read())
            if code:
                raise RuntimeError((args.out/"stderr.log").read_text())
            blob=box.filesystem.read_bytes("/data/"+remote+"/report.json")
            final=json.loads(blob)
            (args.out/"report.json").write_bytes(blob)
            best=final["selected_folder"]
            folder=args.out/best
            folder.mkdir()
            metadata=box.filesystem.read_bytes("/data/"+remote+"/"+best+"/adapter.json")
            (folder/"adapter.json").write_bytes(metadata)
            receipt["fit_wall_s"]=time.monotonic()-start
            (args.out/"launch.json").write_text(json.dumps(receipt,indent=2))
        finally:
            box.terminate()
    # Stream the selected trainable tensors from the committed volume after return.
    output=folder/"tuned.safetensors"
    temp=output.with_suffix(".tmp")
    with temp.open("wb") as handle:
        for chunk in volume.read_file(remote+"/"+best+"/tuned.safetensors"):
            handle.write(chunk)
    if sha256(temp.read_bytes()).hexdigest()!=final["selected_sha256"]:
        raise ValueError("Retrieved adapted parameters changed")
    temp.replace(output)
    print("FROZEN",best,final["selected_sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("loader",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--gpu",choices=("B200","H200"),default="B200")
    main(p.parse_args())
