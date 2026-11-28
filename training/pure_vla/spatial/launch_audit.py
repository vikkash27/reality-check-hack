from pathlib import Path
import json
import sys
import uuid
import modal
from training.pure_vla.launch import IMAGE,VOLUME

prep,output=map(Path,sys.argv[1:])
prepared=json.loads((prep/"launch.json").read_text())["remote"]+"/manifest.json"
output.mkdir(parents=True,exist_ok=False)
name="pure-washer-holdout-"+uuid.uuid4().hex[:12]
remote="runs/"+name+"/membership"
volume=modal.Volume.from_name(VOLUME,environment_name="main")
image=modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
image=image.add_local_file(Path(__file__).parent/"target_audit.py","/probe/target_audit.py")
app=modal.App(name)
with modal.enable_output(),app.run(environment_name="main"):
    box=modal.Sandbox.create("/opt/venv/bin/python","-u","/probe/target_audit.py","/volume","/volume/"+prepared,
                             "/volume/"+remote,app=app,image=image,volumes={"/volume":volume},
                             cpu=2,memory=4096,timeout=1200,block_network=True)
    rec=dict(app=app.app_id,sandbox=box.object_id,remote=remote+"/membership.json",volume=VOLUME)
    (output/"launch.json").write_text(json.dumps(rec,indent=2))
    print("AUDIT",json.dumps(rec),flush=True)
    output_text=box.stdout.read()
    print(output_text,flush=True)
    box.wait(raise_on_termination=False)
    if box.returncode:
        raise RuntimeError(box.stderr.read())
    (output/"membership.json").write_bytes(b"".join(volume.read_file(rec["remote"])))
