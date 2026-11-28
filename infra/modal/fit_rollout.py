"""Run one offline, paired public MuJoCo case in one bounded Modal sandbox.

Run from the team root with the Modal client, after the fit allocation finishes:
  python -m infra.modal.fit_rollout --upstream PATH --fit-source PATH --fit-run RUN --output PATH
Use --prepare-only to build the verified participant engine image without allocating a GPU.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import uuid

from infra.modal.flux_pilot import UPSTREAM
from infra.modal.pilot import CAP, GPU, make_image, save, stage
from infra.modal.stage_flux import REVISION, VOLUME
from tools.import_participant_pack import sha256
from training.modal_pilot import PINNED_POLICY_IMAGE

ROOT = Path(__file__).resolve().parents[2]


def launch(args):
    import modal

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    name = "rc-fit-eval-" + datetime.now(timezone.utc).strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    record = {"run_id": name, "status": "preparing", "seed": args.seed, "task": "bolt_to_tray",
              "image": PINNED_POLICY_IMAGE, "steps": args.steps, "gpu": GPU, "sandbox_timeout_seconds": CAP,
              "volume": VOLUME, "base_revision": REVISION, "upstream_revision": UPSTREAM,
              "fit_run": args.fit_run, "max_gpu_allocations": 1, "official_submission": False}
    save(output / "launch.json", record)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        pack = stage(args.pack, args.archive, root)
        if pack["v13_image"] != PINNED_POLICY_IMAGE:
            raise ValueError("Participant and FLUX image pins disagree")
        record["pack_archive_sha256"] = pack["pack_archive_sha256"]
        base = modal.Image.from_registry(PINNED_POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        image = make_image(base, root)
        with modal.enable_output(), modal.App(name).run(environment_name="main") as app:
            image.build(app)
            record.update(app_id=app.app_id, engine_image_id=image.object_id, status="prepared")
            save(output / "launch.json", record)
            if args.prepare_only:
                return
            if not args.fit_run or Path(args.fit_run).name != args.fit_run or not args.fit_source or not args.upstream:
                raise ValueError("Supply local --fit-source, --upstream, and --fit-run (one directory name)")
            volume = modal.Volume.from_name(VOLUME, environment_name="main")
            exports = {Path(e.path).name for e in volume.listdir("runs/" + args.fit_run)}
            if "report.json" not in exports:
                raise ValueError("Fit report has not been published to the volume")
            source = root / "upstream.tar"
            with source.open("wb") as fp:
                subprocess.run(["git", "-C", str(args.upstream), "archive", UPSTREAM, "src/flux_action"],
                               stdout=fp, check=True)
            with tarfile.open(source) as tar:
                tar.extractall(root, filter="data")
            training = args.fit_source / "training"
            worker = Path(__file__).with_name("fit_rollout_worker.py")
            record.update(fit_source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                                     cwd=args.fit_source, text=True).strip(),
                          worker_sha256=sha256(worker), fit_loader_sha256=sha256(training / "playground_fit.py"),
                          camera_preprocessor_sha256=sha256(training / "playground_fit_data.py"),
                          rollout_source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                                       text=True).strip())
            image = (image.add_local_dir(root / "src", "/upstream")
                     .add_local_dir(training, "/team/training", ignore=["**/__pycache__/**", "*.pyc"])
                     .add_local_file(ROOT / "data_pipeline" / "command_labels.py", "/team/data_pipeline/command_labels.py")
                     .add_local_dir(ROOT / "policy", "/team/policy", ignore=["**/__pycache__/**", "*.pyc"])
                     .add_local_file(worker, "/eval/fit_rollout_worker.py"))
            image.build(app)
            created = time.monotonic()
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python", "-u", "/eval/fit_rollout_worker.py", args.fit_run, str(args.seed),
                str(args.steps), name, app=app, image=image, name=name, gpu=GPU, cpu=4, memory=65536,
                timeout=CAP, block_network=True, volumes={"/flux": volume},
                env={"PYTHONPATH": "/team:/upstream:/pilot", "F3_NATTEN_BACKEND": "flex-fna", "HF_HUB_OFFLINE": "1",
                     "TRANSFORMERS_OFFLINE": "1", "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                     "NVIDIA_DRIVER_CAPABILITIES": "all", "__EGL_VENDOR_LIBRARY_FILENAMES": "/scratch/nvidia-egl.json",
                     "TMPDIR": "/tmp", "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"})
            record.update(status="running", sandbox_id=sb.object_id)
            save(output / "launch.json", record)
            try:
                with (output / "stdout.log").open("w") as log:
                    for line in sb.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        if line.startswith("RESULT "):
                            save(output / "result.json", json.loads(line.removeprefix("RESULT ")))
                sb.wait(raise_on_termination=False)
                errors = sb.stderr.read()
                (output / "stderr.log").write_text(errors)
                if sb.returncode:
                    raise RuntimeError(f"Sandbox exited {sb.returncode}: {errors[-3000:]}")
                if not (output / "result.json").exists():
                    raise RuntimeError("Sandbox produced no paired result")
                record["status"] = "finished"
            finally:
                sb.terminate()
                record["elapsed_seconds"] = round(time.monotonic() - created, 3)
                save(output / "launch.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=Path.home() / "Downloads/reality-check-practice")
    p.add_argument("--archive", type=Path, default=Path.home() / "Downloads/reality-check-contestant-pack.zip")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--fit-run")
    p.add_argument("--fit-source", type=Path)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--steps", type=int, default=1200, choices=[*range(1, 257), 1200], metavar="1..256|1200")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True, type=Path)
    launch(p.parse_args())
