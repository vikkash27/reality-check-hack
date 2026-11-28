"""Prepare existing private Modal data in place, then allocate one GPU to its fit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import uuid

import modal

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
VOLUME = "reality-check-flux3-pilot"


def run(args):
    source = Path(__file__).resolve().parent
    name = "pure-vla-" + uuid.uuid4().hex[:10]
    args.output.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    # Only tracked trainer/preparation source crosses the boundary.
    files = ["model.py", "fit.py", "__init__.py"]
    for f in files:
        image = image.add_local_file(source / f, "/team/training/pure_vla/" + f)
    image = image.add_local_file(args.prepare, "/team/remote_prepare.py")
    app = modal.App(name)
    start = time.monotonic()
    remote = "runs/" + name
    staged = "/existing/" + remote + "/input"
    rec = dict(run=name, image=IMAGE, gpu_request=args.gpu, volume=VOLUME, source_index_sha256=INDEX,
               code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               sources={f: sha256((source / f).read_bytes()).hexdigest() for f in files},
               prepare_source_sha256=sha256(args.prepare.read_bytes()).hexdigest(), remote=remote)

    def save():
        (args.output / "launch.json").write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec), flush=True)

    def wait(box, stage):
        with (args.output / (stage + ".log")).open("w") as log:
            for line in box.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        box.wait(raise_on_termination=False)
        errors = box.stderr.read()
        (args.output / (stage + ".stderr")).write_text(errors)
        rec[stage + "_exit"] = box.returncode
        save()
        if box.returncode:
            raise RuntimeError(errors)

    with modal.enable_output(), app.run(environment_name="main"):
        rec["app"] = app.app_id
        common = dict(app=app, image=image, cpu=8, memory=24576, block_network=True,
                      env={"PYTHONPATH": "/team", "PYTHONDONTWRITEBYTECODE": "1"},
                      volumes={"/existing": volume})
        prep = modal.Sandbox.create("/opt/venv/bin/python", "-u", "/team/remote_prepare.py",
                                    "--volume", "/existing", "--output", staged,
                                    timeout=1200, **common)
        rec["prepare_cpu_sandbox"] = prep.object_id
        save()
        wait(prep, "prepare")
        rec["prepared_seconds"] = time.monotonic() - start
        gpu_start = time.monotonic()
        trainer = modal.Sandbox.create("/opt/venv/bin/python", "-u", "-m", "training.pure_vla.fit", staged,
                                       "/existing/" + remote + "/trained", "--steps", str(args.steps),
                                       "--parts", "original300", gpu=args.gpu, timeout=600, **common)
        rec["fit_gpu_sandbox"] = trainer.object_id
        save()
        wait(trainer, "fit")
        rec["gpu_allocation_wall_seconds"] = time.monotonic() - gpu_start
        rec["elapsed_seconds"] = time.monotonic() - start
        save()
        for f in ("model.pt", "report.json"):
            (args.output / f).write_bytes(b"".join(volume.read_file(remote + "/trained/" + f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prepare", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gpu", choices=["B200", "H200"], default="B200")
    p.add_argument("--steps", type=int, default=1200)
    run(p.parse_args())
