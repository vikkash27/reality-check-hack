"""Check independently selected exports in separate fresh processes on a single judged GPU."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import modal
from training.pure_vla.launch import IMAGE,VOLUME
from training.pure_vla.spatial.launch_fit import lines

fit,pack,bench,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=False)
arms=("action-only","future-015")
while not all((fit/k/"report.json").exists() for k in arms):
    time.sleep(2)
reports={k:json.loads((fit/k/"report.json").read_text()) for k in arms}
for field in ("policy_initial_sha256","sampler_sha256","validation","state_mean","state_std"):
    if reports[arms[0]][field]!=reports[arms[1]][field]:
        raise ValueError(f"Paired invariant differs: {field}")
source=Path(__file__).resolve().parents[2]
expected="fe4dde75b7b588631ec61c28f8b6c8ace0c54e69291b97dbf994ec9e26655221"
if sha256(bench.read_bytes()).hexdigest()!=expected:
    raise ValueError("Evaluator changed")
image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
image=image.add_local_dir(pack/"engine","/engine",ignore=["**/__pycache__","**/.venv"])
image=image.add_local_file(pack/"PUBLISHED_FROM","/pack/PUBLISHED_FROM")
image=image.add_local_file(bench,"/team/benchmark.py")
sources={}
for f in ("model.py","__init__.py","rtx_check.py","participant.py","spatial/model.py","spatial/__init__.py",
          "spatial/participant.py","spatial/rtx.py"):
    image=image.add_local_file(source/f,"/team/training/pure_vla/"+f)
    sources[f]=sha256((source/f).read_bytes()).hexdigest()
volume=modal.Volume.from_name(VOLUME,environment_name="main").read_only()
app=modal.App("pure-broader-pair-rtx")
with modal.enable_output(),app.run(environment_name="main"):
    start=time.monotonic()
    box=modal.Sandbox.create("sleep","1500",app=app,image=image,cpu=4,memory=12288,gpu="RTX-PRO-6000",
                             timeout=1500,block_network=True,volumes={"/existing":volume},
                             env={"PYTHONPATH":"/team:/engine","NVIDIA_DRIVER_CAPABILITIES":"all","PYTHONDONTWRITEBYTECODE":"1"})
    rec=dict(app=app.app_id,sandbox=box.object_id,image=IMAGE,benchmark_sha256=expected,sources=sources)
    (out/"launch.json").write_text(json.dumps(rec,indent=2))
    print("LAUNCH",json.dumps(rec),flush=True)
    try:
        for arm in arms:
            sub=out/arm
            sub.mkdir()
            train=json.loads((fit/arm/"launch.json").read_text())
            model=reports[arm]
            selected=train["remote"]+"/"+model["selected_file"]
            (sub/"launch.json").write_text(json.dumps({**rec,"checkpoint":selected,"sha256":model["selected_sha256"]},indent=2))
            cloud_scratch="/scratch/"+arm
            proc=box.exec("/opt/venv/bin/python","-u","-m","training.pure_vla.spatial.rtx",
                          selected,model["selected_sha256"],cloud_scratch,timeout=670)
            with (sub/"stdout.log").open("w") as log:
                for line in lines(proc.stdout):
                    log.write(line); log.flush()
                    print(arm,line,end="",flush=True)
            code=proc.wait()
            (sub/"stderr.log").write_text(proc.stderr.read())
            if code:
                raise RuntimeError((sub/"stderr.log").read_text())
            blob=box.filesystem.read_bytes(cloud_scratch+"/spatial-rtx.json")
            (sub/"report.json").write_bytes(blob)
        rec["elapsed_s"]=time.monotonic()-start
        (out/"launch.json").write_text(json.dumps(rec,indent=2))
    finally:
        box.terminate()
