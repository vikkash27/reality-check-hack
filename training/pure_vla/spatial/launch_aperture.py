from pathlib import Path
import json
import sys
import uuid
import modal
from training.pure_vla.launch import IMAGE,VOLUME

membership,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=False)
inp=json.loads((membership/"launch.json").read_text())["remote"]
remote="runs/spatial-aperture-"+uuid.uuid4().hex[:10]
image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
for f in ("target_audit.py","aperture_audit.py"):
    image=image.add_local_file(Path(__file__).parent/f,"/probe/"+f)
volume=modal.Volume.from_name(VOLUME,environment_name="main")
app=modal.App("spatial-no-washer-label-audit")
with modal.enable_output(),app.run(environment_name="main"):
    box=modal.Sandbox.create("/opt/venv/bin/python","-u","/probe/aperture_audit.py","/volume","/volume/"+inp,"/volume/"+remote,
                             app=app,image=image,cpu=2,memory=4096,timeout=900,block_network=True,volumes={"/volume":volume})
    (out/"launch.json").write_text(json.dumps(dict(app=app.app_id,sandbox=box.object_id,remote=remote),indent=2))
    print(box.stdout.read(),flush=True)
    box.wait(raise_on_termination=False)
    if box.returncode:
        raise RuntimeError(box.stderr.read())
    (out/"report.json").write_bytes(b"".join(volume.read_file(remote+"/aperture.json")))
