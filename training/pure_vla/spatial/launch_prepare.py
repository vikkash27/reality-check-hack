import json
from pathlib import Path
import sys
import time
import uuid
import modal
from training.pure_vla.launch import IMAGE, VOLUME

local = Path(sys.argv[1])
local.mkdir(parents=True,exist_ok=False)
name = "pure-spatial-" + uuid.uuid4().hex[:12]
source = Path(__file__).parent/"prepare.py"
image = modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"]).add_local_file(source,"/probe/prepare.py")
volume = modal.Volume.from_name(VOLUME,environment_name="main")
app = modal.App(name)
remote = "runs/" + name + "/data"
start = time.monotonic()
with modal.enable_output(),app.run(environment_name="main"):
    box = modal.Sandbox.create("/opt/venv/bin/python","-u","/probe/prepare.py","/volume","/volume/"+remote,
                               app=app,image=image,cpu=6,memory=16384,timeout=1800,block_network=True,volumes={"/volume":volume})
    rec = dict(app=app.app_id,sandbox=box.object_id,run=name,volume=VOLUME,remote=remote,image=IMAGE)
    (local/"launch.json").write_text(json.dumps(rec,indent=2))
    print(json.dumps(rec),flush=True)
    for line in box.stdout:
        print(line,end="",flush=True)
    box.wait(raise_on_termination=False)
    if box.returncode:
        raise RuntimeError(box.stderr.read())
    (local/"manifest.json").write_bytes(b"".join(volume.read_file(remote+"/manifest.json")))
    rec["elapsed_seconds"]=time.monotonic()-start
    (local/"launch.json").write_text(json.dumps(rec,indent=2))
