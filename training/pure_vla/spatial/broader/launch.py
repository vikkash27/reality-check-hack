"""Run both predeclared arms on one assigned GPU. All supervision is already resident."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

import modal
from training.pure_vla.launch import VOLUME,IMAGE
from training.pure_vla.spatial.launch_fit import lines

ORIGINAL="runs/pure-spatial-24395d6b7fef/data"
MEMBERSHIP="runs/pure-washer-holdout-ffdfbfd83f5d/membership/membership.json"
EXTRA="runs/pure-expanded-data-a11a6b3cd0b7/data"
EXTRA_SHA="a4ff90c7abc6c7c26104c7a57f786ff740d89e28bf6ca1920ced56c3f0e0c07d"


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    name="spatial-broader-pair-"+uuid.uuid4().hex[:10]
    src=Path(__file__).resolve().parents[2]
    files=("__init__.py","model.py","spatial/__init__.py","spatial/model.py","spatial/fit.py",
           "spatial/broader/__init__.py","spatial/broader/future.py","spatial/broader/fit.py")
    image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
    sources={}
    for f in files:
        image=image.add_local_file(src/f,"/team/training/pure_vla/"+f)
        sources[f]=sha256((src/f).read_bytes()).hexdigest()
    volume=modal.Volume.from_name(VOLUME,environment_name="main")
    # Read back the staged manifest before acquiring the accelerator.
    raw=b"".join(volume.read_file(EXTRA+"/manifest.json"))
    doc=json.loads(raw)
    if sha256(raw).hexdigest()!=EXTRA_SHA or (doc["windows"],doc["trajectories"],doc["unique_scene_groups"])!=(1044,37,33):
        raise ValueError("Unexpected expanded corpus")
    app=modal.App(name)
    begin=time.monotonic()
    with modal.enable_output(),app.run(environment_name="main"):
        box=modal.Sandbox.create("sleep","3600",app=app,image=image,gpu="B200",cpu=4,memory=24576,
                                 volumes={"/volume":volume},timeout=3600,block_network=True,
                                 env={"PYTHONPATH":"/team","PYTHONDONTWRITEBYTECODE":"1"})
        rec=dict(app=app.app_id,sandbox=box.object_id,gpu_requested="B200",run=name,volume=VOLUME,image=IMAGE,
                 extra=EXTRA,extra_sha256=EXTRA_SHA,original=ORIGINAL,membership=MEMBERSHIP,sources=sources,
                 commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
        (out/"launch.json").write_text(json.dumps(rec,indent=2))
        print("LAUNCH",json.dumps(rec),flush=True)
        try:
            for arm,weight in (("action-only","0"),("future-015",".15")):
                sub=out/arm
                sub.mkdir()
                remote="runs/"+name+"/"+arm
                (sub/"launch.json").write_text(json.dumps({**rec,"remote":remote,"aux_weight":float(weight)},indent=2))
                proc=box.exec("/opt/venv/bin/python","-u","-m","training.pure_vla.spatial.broader.fit",
                              "/volume/"+ORIGINAL,"/volume/"+MEMBERSHIP,"/volume/"+EXTRA,"/volume/"+remote,
                              "--extra-sha",EXTRA_SHA,"--aux",weight,"--steps","4000","--batch","96",timeout=1600)
                with (sub/"stdout.log").open("w") as log:
                    for line in lines(proc.stdout):
                        print(arm,line,end="",flush=True)
                        log.write(line)
                        log.flush()
                        if line.startswith("CHECKPOINT "):
                            msg=json.loads(line.partition(" ")[2])
                            blob=box.filesystem.read_bytes("/volume/"+remote+"/"+msg["file"])
                            if sha256(blob).hexdigest()!=msg["sha256"]:
                                raise ValueError("Invalid export bytes")
                            dest=sub/msg["file"]
                            tmp=dest.with_suffix(".tmp")
                            tmp.write_bytes(blob)
                            tmp.replace(dest)
                code=proc.wait()
                (sub/"stderr.log").write_text(proc.stderr.read())
                if code:
                    raise RuntimeError((sub/"stderr.log").read_text())
                result=box.filesystem.read_bytes("/volume/"+remote+"/report.json")
                final=sub/"report.json"
                tmp=final.with_suffix(".tmp")
                tmp.write_bytes(result)
                tmp.replace(final)
                r=json.loads(result)
                print("FROZEN",arm,r["selected_file"],r["selected_sha256"],flush=True)
            a,b=[json.loads((out/v/"report.json").read_text()) for v in ("action-only","future-015")]
            for k in ("seed","batch","steps","sampler_sha256","state_mean","state_std","policy_initial_sha256",
                      "auxiliary_initial_sha256","sample_counts","validation","original_membership_sha256","extra_manifest_sha256"):
                if a[k]!=b[k]:
                    raise ValueError(f"Unmatched comparison field: {k}")
            rec["elapsed_s"]=time.monotonic()-begin
            rec["matched"]=True
            (out/"launch.json").write_text(json.dumps(rec,indent=2))
        finally:
            box.terminate()


if __name__=="__main__":
    main(Path(sys.argv[1]))
