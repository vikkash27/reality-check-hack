"""Recreate from a checkout of c30e517 with the verified pack and cached Kazy release."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import modal

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from evaluation.challengers.combined.export import export
from evaluation.kazy_release import CODE, MODEL
from infra.modal.pilot import GPU, make_image, save, stage
from tools.import_participant_pack import sha256

REV = "c30e5172294a2f3a14319cd096f0668f50b4fcef"
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
CAP = 660


def files(directory):
    return {p.relative_to(directory).as_posix(): sha256(p)
            for p in sorted(directory.rglob("*")) if p.is_file()}


def run(args):
    tracked = ["evaluation/challengers", "evaluation/kazy_release.py", "infra/modal", "tools/import_participant_pack.py",
               "configs/participant_pack.json", "scripts/make_smoke_weights.py"]
    subprocess.run(["git", "diff", "--exit-code", REV, "--", *tracked], check=True, stdout=subprocess.DEVNULL)
    args.output.mkdir(parents=True, exist_ok=False)
    run_id = "rc-combined-" + datetime.now(timezone.utc).strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:5]
    release = args.release_cache / (CODE + "-" + MODEL)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pack = stage(args.pack, args.archive, root)
        for directory in ("submission", "weights"):
            shutil.rmtree(root / directory)
        export(root / "submission", release)
        shutil.copytree(release / "weights", root / "weights")
        official = args.pack / "starter/scripts/selftest.py"
        assert sha256(official) == sha256(root / "submission/scripts/selftest.py")
        inputs = {key: files(root / key) for key in ("submission", "weights")}
        save(args.output / "inputs.json", inputs)
        record = {k: pack[k] for k in ("v13_image", "v13_config_digest", "release", "pack_published_from",
                                        "pack_archive_sha256", "engine_requirements_sha256")}
        record.update(source_revision=REV, base_code=CODE, calibration_revision=MODEL, run_id=run_id,
                      cap_seconds=CAP, cpu=4, memory_mib=12288, gpu=GPU, calibration_tree_verified=True,
                      official_selftest_sha256=sha256(official), client=modal.__version__,
                      launcher_sha256=sha256(Path(__file__)), probe_sha256=sha256(HERE / "probe.py"))
        save(args.output / "launch.json", record)
        base = modal.Image.from_registry(record["v13_image"],
                                         setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        image = (make_image(base, root).add_local_file(HERE / "probe.py", "/gate/probe.py")
                 .add_local_file(args.output / "inputs.json", "/gate/inputs.json"))
        env = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all",
               "__EGL_VENDOR_LIBRARY_FILENAMES": "/scratch/nvidia-egl.json",
               "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        with modal.App(run_id).run(environment_name="main") as app:
            base.build(app)
            image.build(app)
            record.update(app_id=app.app_id, derived_image=image.object_id, base_modal_image=base.object_id)
            save(args.output / "launch.json", record)
            def case(task):
                t0 = time.monotonic()
                sb = modal.Sandbox.create("/opt/venv/bin/python", "-u", "/gate/probe.py", task,
                    app=app, image=image, name=run_id + "-" + task.replace("_", "-"), block_network=True,
                    gpu=GPU, cpu=4, memory=12288, timeout=CAP, env=env)
                report = {"sandbox_id": sb.object_id, "task": task, "seed": 0}
                path = args.output / (task + ".json")
                save(path, report)
                try:
                    for line in sb.stdout:
                        label, data = line.rstrip().split(" ", 1)
                        report[label] = json.loads(data)
                        save(path, report)
                        print(task, label, flush=True)
                    sb.wait(raise_on_termination=False)
                    report.update(exit=sb.returncode, stderr=sb.stderr.read())
                finally:
                    sb.terminate()
                    report.update(terminate_returned=True, create_to_cleanup_s=time.monotonic()-t0)
                    save(path, report)
                return report["exit"]
            with ThreadPoolExecutor(max_workers=2) as pool:
                codes = list(pool.map(case, TASKS))
            if any(codes):
                raise RuntimeError(f"Worker exit codes {codes}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--release-cache", required=True, type=Path)
    cli.add_argument("--archive", default=Path.home() / "Downloads/reality-check-contestant-pack.zip", type=Path)
    cli.add_argument("--pack", default=Path.home() / "Downloads/reality-check-practice", type=Path)
    run(cli.parse_args())
