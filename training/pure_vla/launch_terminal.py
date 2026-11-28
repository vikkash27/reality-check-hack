"""Modal physical development replay using the previously staged organiser engine."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import modal
from .launch import IMAGE, VOLUME

p = argparse.ArgumentParser()
p.add_argument("pack", type=Path)
p.add_argument("benchmark", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--cpu", type=int, choices=(2, 4, 8), default=4)
p.add_argument("--gpu", choices=("RTX-PRO-6000", "B200"), default="RTX-PRO-6000")
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
source = Path(__file__).resolve().parent
pack = (args.pack / "PUBLISHED_FROM").read_text().strip()
assert pack == "60b22acaa2deda6b93b18d8af04e178f62a7c561"
image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
image = image.add_local_dir(args.pack / "engine", "/engine", ignore=["**/__pycache__", "**/.venv"])
image = image.add_local_file(args.pack / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM")
image = image.add_local_file(args.benchmark, "/team/benchmark.py")
for f in ("model.py", "__init__.py", "terminal.py"):
    image = image.add_local_file(source / f, "/team/training/pure_vla/" + f)
vol = modal.Volume.from_name(VOLUME, environment_name="main").read_only()
app = modal.App("pure-vla-four-dev-terminal")
start = time.monotonic()
with modal.enable_output(), app.run(environment_name="main"):
    box = modal.Sandbox.create("sleep", "420", app=app, image=image, cpu=args.cpu, memory=8192, gpu=args.gpu,
                               timeout=420, block_network=True, volumes={"/weights":vol},
                               env={"PYTHONPATH":"/team:/engine", "NVIDIA_DRIVER_CAPABILITIES":"all",
                                    "PYTHONDONTWRITEBYTECODE":"1"})
    rec = dict(app=app.app_id, sandbox=box.object_id, image=IMAGE, pack=pack, cpu=args.cpu, gpu=args.gpu,
               benchmark_sha256=sha256(args.benchmark.read_bytes()).hexdigest())
    (args.output/"launch.json").write_text(json.dumps(rec,indent=2))
    try:
        proc = box.exec("/opt/venv/bin/python", "-u", "-m", "training.pure_vla.terminal", timeout=375)
        with (args.output/"stdout.log").open("w") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line,end="",flush=True)
        code = proc.wait()
        errors = proc.stderr.read()
        (args.output/"stderr.log").write_text(errors)
        if code:
            raise RuntimeError(errors)
        (args.output/"report.json").write_bytes(box.filesystem.read_bytes("/scratch/terminal.json"))
        rec["elapsed_s"] = time.monotonic()-start
        (args.output/"launch.json").write_text(json.dumps(rec,indent=2))
    finally:
        box.terminate()
