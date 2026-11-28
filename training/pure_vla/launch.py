"""Request a single bounded Blackwell worker and download its immutable result."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import uuid

import modal

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
p = argparse.ArgumentParser()
p.add_argument("data", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--gpu", choices=["B200", "H200"], default="B200")
p.add_argument("--parts", nargs="+", required=True)
p.add_argument("--steps", type=int, default=1200)
args = p.parse_args()
source = Path(__file__).resolve().parent
run = "pure-vla-" + uuid.uuid4().hex[:10]
args.output.mkdir(parents=True, exist_ok=False)
volume = modal.Volume.from_name("reality-check-flux3-pilot", environment_name="main")
image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
for f in ["model.py", "fit.py", "__init__.py"]:
    image = image.add_local_file(source / f, "/team/training/pure_vla/" + f)
for f in ["manifest.json"] + [n + suffix for n in args.parts for suffix in (".npz", "-rows.json")]:
    image = image.add_local_file(args.data / f, "/inputs/" + f)
app = modal.App(run)
start = time.monotonic()
with modal.enable_output(), app.run(environment_name="main"):
    run_dir = "/weights/runs/" + run
    box = modal.Sandbox.create("/opt/venv/bin/python", "-u", "-m", "training.pure_vla.fit", "/inputs",
                               run_dir, "--steps", str(args.steps), "--parts", *args.parts,
                               app=app, image=image, gpu=args.gpu, cpu=4, memory=24576,
                               timeout=720, block_network=True, volumes={"/weights": volume},
                               env={"PYTHONPATH": "/team", "PYTHONDONTWRITEBYTECODE": "1"})
    rec = dict(app=app.app_id, sandbox=box.object_id, run=run, image=IMAGE, gpu_request=args.gpu,
               code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               sources={f.name:sha256(f.read_bytes()).hexdigest() for f in source.glob("*.py")},
               data_manifest_sha256=sha256((args.data / "manifest.json").read_bytes()).hexdigest(),
               parts=args.parts, volume="reality-check-flux3-pilot", remote_dir=run_dir,
               launch_seconds=time.monotonic()-start)
    def save():
        (args.output / "launch.json").write_text(json.dumps(rec, indent=2))
    save()
    print(json.dumps(rec), flush=True)
    try:
        with (args.output / "stdout.log").open("w") as log:
            for line in box.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        box.wait(raise_on_termination=False)
        rec["exit_code"] = box.returncode
        rec["elapsed_seconds"] = time.monotonic()-start
        save()
        errors = box.stderr.read()
        (args.output / "stderr.log").write_text(errors)
        if box.returncode:
            raise RuntimeError(errors)
    finally:
        box.terminate()
    for f in ("model.pt", "report.json"):
        (args.output / f).write_bytes(b"".join(volume.read_file("runs/" + run + "/" + f)))
