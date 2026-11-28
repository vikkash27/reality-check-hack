"""Run final selected model only after the predeclared held-out validation decision exists."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import modal
from training.pure_vla.launch import IMAGE,VOLUME

fit,pack,bench,out=map(Path,sys.argv[1:5])
grounded=sys.argv[5:]==["grounded"]
if sys.argv[5:] and not grounded:
    raise ValueError("Unknown policy")
out.mkdir(parents=True,exist_ok=False)
while not (fit/"report.json").exists():
    time.sleep(2)
model=json.loads((fit/"report.json").read_text())
receipt=json.loads((fit/"launch.json").read_text())
selected=receipt["remote"]+"/"+model["selected_file"]
source=Path(__file__).resolve().parents[1]
if sha256(bench.read_bytes()).hexdigest()!="fe4dde75b7b588631ec61c28f8b6c8ace0c54e69291b97dbf994ec9e26655221":
    raise ValueError("Frozen native evaluator changed")
image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
image=image.add_local_dir(pack/"engine","/engine",ignore=["**/__pycache__","**/.venv"])
image=image.add_local_file(pack/"PUBLISHED_FROM","/pack/PUBLISHED_FROM")
image=image.add_local_file(bench,"/team/benchmark.py")
sources={}
files=("model.py","__init__.py","rtx_check.py","participant.py","spatial/model.py","spatial/__init__.py",
          "spatial/participant.py","spatial/rtx.py")
if grounded:
    files+=("spatial/grounded/__init__.py","spatial/grounded/model.py","spatial/grounded/participant.py")
for f in files:
    image=image.add_local_file(source/f,"/team/training/pure_vla/"+f)
    sources[f]=sha256((source/f).read_bytes()).hexdigest()
volume=modal.Volume.from_name(VOLUME,environment_name="main").read_only()
app=modal.App("pure-spatial-selected-rtx")
with modal.enable_output(),app.run(environment_name="main"):
    start=time.monotonic()
    box=modal.Sandbox.create("sleep","900",app=app,image=image,cpu=4,memory=12288,gpu="RTX-PRO-6000",
                             timeout=900,block_network=True,volumes={"/existing":volume},
                             env={"PYTHONPATH":"/team:/engine","NVIDIA_DRIVER_CAPABILITIES":"all",
                                  "PYTHONDONTWRITEBYTECODE":"1","RC_EVALUATION_POLICY":"grounded" if grounded else "spatial"})
    rec=dict(app=app.app_id,sandbox=box.object_id,model=selected,sha256=model["selected_sha256"],image=IMAGE,
             benchmark_sha256=sha256(bench.read_bytes()).hexdigest(),sources=sources)
    (out/"launch.json").write_text(json.dumps(rec,indent=2))
    print("LAUNCHED",json.dumps(rec),flush=True)
    try:
        proc=box.exec("/opt/venv/bin/python","-u","-m","training.pure_vla.spatial.rtx",selected,model["selected_sha256"],timeout=835)
        with (out/"stdout.log").open("w") as log:
            for line in proc.stdout:
                print(line,end="",flush=True)
                log.write(line)
                log.flush()
        code=proc.wait()
        (out/"stderr.log").write_text(proc.stderr.read())
        if code:
            raise RuntimeError((out/"stderr.log").read_text())
        (out/"report.json").write_bytes(box.filesystem.read_bytes("/scratch/spatial-rtx.json"))
        rec["elapsed_s"]=time.monotonic()-start
        (out/"launch.json").write_text(json.dumps(rec,indent=2))
    finally:
        box.terminate()
