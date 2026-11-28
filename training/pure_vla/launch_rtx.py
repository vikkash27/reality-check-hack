"""Time the private cloud model in the judged RTX image with networking blocked."""
import argparse
import json
from pathlib import Path
import time
import modal

from .launch import IMAGE, VOLUME

p = argparse.ArgumentParser()
p.add_argument("trained", help="Trained checkpoint directory relative to team volume")
p.add_argument("output", type=Path)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
source = Path(__file__).resolve().parent
image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
for f in ("__init__.py", "model.py", "participant.py", "rtx_check.py"):
    image = image.add_local_file(source / f, "/team/training/pure_vla/" + f)
volume = modal.Volume.from_name(VOLUME, environment_name="main").read_only()
app = modal.App("pure-vla-rtx-latency")
start = time.monotonic()
with modal.enable_output(), app.run(environment_name="main"):
    box = modal.Sandbox.create("/opt/venv/bin/python", "-u", "-m", "training.pure_vla.rtx_check",
                               "/existing", "/existing/" + args.trained, image=image, app=app,
                               cpu=4, memory=8192, timeout=180, gpu="RTX-PRO-6000", block_network=True,
                               volumes={"/existing": volume}, env={"PYTHONPATH": "/team"})
    record = dict(app=app.app_id, sandbox=box.object_id, checkpoint=args.trained, image=IMAGE)
    (args.output / "launch.json").write_text(json.dumps(record, indent=2))
    output = box.stdout.read()
    print(output, flush=True)
    box.wait(raise_on_termination=False)
    record.update(returncode=box.returncode, elapsed_s=time.monotonic() - start)
    (args.output / "launch.json").write_text(json.dumps(record, indent=2))
    if box.returncode:
        raise RuntimeError(box.stderr.read())
    (args.output / "report.json").write_text(json.dumps(json.loads(output.strip().splitlines()[-1]), indent=2))
