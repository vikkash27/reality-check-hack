"""Launch the spatial fit on already-staged data and retrieve checkpoints as they improve."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import uuid

import modal
from training.pure_vla.launch import IMAGE, VOLUME


def lines(stream):
    pending=""
    for chunk in stream:
        complete=(pending+chunk).split("\n")
        pending=complete.pop()
        for item in complete:
            yield item+"\n"
    if pending:
        yield pending


def main(args):
    args.out.mkdir(parents=True,exist_ok=False)
    while not (args.audit/"membership.json").exists():
        time.sleep(2)
    prep=json.loads((args.preparation/"launch.json").read_text())
    prepared=json.loads((args.preparation/"manifest.json").read_text())
    if prepared["train_parents"]!=300 or prepared["validation_parents"]!=12:
        raise ValueError("Incomplete prepared data")
    membership=(args.audit/"membership.json").read_bytes()
    membership_sha=sha256(membership).hexdigest()
    audit=json.loads(membership)
    cert_data=args.certificate.read_bytes()
    cert_sha=sha256(cert_data).hexdigest()
    if cert_sha!="0820fb4efbeded98213ab6b8d5d315feb757daf9776b7f740a33375eccdb7523":
        raise ValueError("Wrong independent certificate")
    cert=json.loads(cert_data)
    proofs=json.loads(args.certificate.with_name("parents.json").read_text())
    p_by_seed={r["seed"]:r for r in proofs}
    for r in audit["records"]:
        proof=p_by_seed[r["seed"]]
        if (proof["trajectory_sha256"]!=r["trajectory_sha256"] or proof["initial_hash"]!=r["initial_hash"]
                or proof["family"]!=r["family"] or proof["selected"]!=(r["role"]=="retained")
                or any(a.startswith("washer") for a in proof["target_assets"])!=(r["role"]=="excluded_washer")):
            raise ValueError("Cloud and independently audited asset identity differ")
    for split in ("train","validation"):
        if set(cert[split+"_seeds"])!=set(audit["partitions"]["retained_"+split]["seeds"]):
            raise ValueError("Independent asset certificate membership differs")
    remote_audit=json.loads((args.audit/"launch.json").read_text())["remote"]
    src=Path(__file__).resolve().parents[1]
    name="spatial-no-washer-"+uuid.uuid4().hex[:10]
    remote="runs/"+name+"/trained"
    app=modal.App(name)
    volume=modal.Volume.from_name(VOLUME,environment_name="main")
    image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
    sources={}
    for f in ("__init__.py","model.py","spatial/__init__.py","spatial/model.py","spatial/fit.py"):
        image=image.add_local_file(src/f,"/team/training/pure_vla/"+f)
        sources[f]=sha256((src/f).read_bytes()).hexdigest()
    with modal.enable_output(),app.run(environment_name="main"):
        start=time.monotonic()
        box=modal.Sandbox.create("sleep","3600",app=app,image=image,cpu=4,memory=24576,gpu=args.gpu,
                                 timeout=3600,block_network=True,volumes={"/volume":volume},
                                 env={"PYTHONPATH":"/team","PYTHONDONTWRITEBYTECODE":"1"})
        rec=dict(app=app.app_id,sandbox=box.object_id,name=name,gpu_requested=args.gpu,volume=VOLUME,
                 input=prep["remote"],remote=remote,membership_sha256=membership_sha,independent_asset_certificate=cert_sha,image=IMAGE,steps=args.steps,batch=args.batch,
                 prepared_manifest_sha256=sha256((args.preparation/"manifest.json").read_bytes()).hexdigest(),
                 sources=sources,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
        (args.out/"launch.json").write_text(json.dumps(rec,indent=2))
        print("LAUNCH",json.dumps(rec),flush=True)
        try:
            proc=box.exec("/opt/venv/bin/python","-u","-m","training.pure_vla.spatial.fit",
                          "/volume/"+prep["remote"],"/volume/"+remote,"--steps",str(args.steps),
                          "--batch",str(args.batch),"--membership","/volume/"+remote_audit,
                          "--membership-sha256",membership_sha,timeout=3450)
            with (args.out/"stdout.log").open("w") as log:
                for line in lines(proc.stdout):
                    log.write(line)
                    log.flush()
                    print(line,end="",flush=True)
                    if line.startswith("CHECKPOINT "):
                        ck=json.loads(line.partition(" ")[2])
                        data=box.filesystem.read_bytes("/volume/"+remote+"/"+ck["file"])
                        if sha256(data).hexdigest()!=ck["sha256"]:
                            raise ValueError("Changed checkpoint in transit")
                        tmp=args.out/(ck["file"]+".tmp")
                        tmp.write_bytes(data)
                        tmp.replace(args.out/ck["file"])
                        print("LOCAL_CHECKPOINT",ck["file"],ck["sha256"],flush=True)
            code=proc.wait()
            (args.out/"stderr.log").write_text(proc.stderr.read())
            if code:
                raise RuntimeError((args.out/"stderr.log").read_text())
            data=box.filesystem.read_bytes("/volume/"+remote+"/report.json")
            (args.out/"report.json").write_bytes(data)
            rec["elapsed_s"]=time.monotonic()-start
            (args.out/"launch.json").write_text(json.dumps(rec,indent=2))
        finally:
            box.terminate()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("preparation",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--certificate",type=Path,required=True)
    p.add_argument("--gpu",choices=("B200","H200"),default="B200")
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--batch",type=int,default=96)
    main(p.parse_args())
