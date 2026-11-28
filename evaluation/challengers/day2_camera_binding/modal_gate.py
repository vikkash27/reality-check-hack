"""Run four bounded offline AMD64 portability shards and the exact-export self-test."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

import modal

HERE = Path(__file__).resolve().parent
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
PY = "/opt/venv/bin/python"
CPU, MEMORY, TIMEOUT = 2, 4096, 360
ENVIRONMENT = "main"
EXCLUDE = ["**/__pycache__/**", "**/.DS_Store", "**/.git/**"]
ARMS = ("champion", "challenger")
SEEDS = (7144251, 7144252)

SELFTEST = """
import os
from pathlib import Path
import subprocess
import sys
for directory in ('/scratch', '/scratch/tmp', '/scratch/home'):
    Path(directory).mkdir(exist_ok=True)
    os.chown(directory, 10001, 10001)
env = {**os.environ, 'HOME': '/scratch/home', 'TMPDIR': '/scratch/tmp',
       'RC_WEIGHTS_DIR': '/weights', 'HF_HUB_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
result = subprocess.run([sys.executable, '-I', 'scripts/selftest.py', '--weights', '/weights'],
                        cwd='/submission', env=env, text=True, capture_output=True,
                        user=10001, group=10001, extra_groups=[], timeout=120)
print(result.stderr, end='', file=sys.stderr)
print(result.stdout, end='')
if result.returncode or not result.stdout.rstrip().endswith('ALL PASS'):
    sys.exit(1)
"""


def main(pack, weights, arms, output, release_check, seed):
    output.mkdir(parents=True)
    name = "day2-camera-binding-" + uuid4().hex[:8]
    app = modal.App(name)
    seeds = SEEDS if seed is None else (seed,)
    launch = dict(run=name, base=IMAGE, cpu=CPU, memory_mib=MEMORY, gpu=0,
                  timeout_s=TIMEOUT, environment=ENVIRONMENT, seeds=seeds,
                  release_check=release_check)
    with TemporaryDirectory() as temp, modal.enable_output(), app.run(environment_name=ENVIRONMENT):
        requirements = Path(temp) / "requirements.txt"
        subprocess.run(["uv", "export", "--project", str(pack / "engine"), "--frozen", "--no-dev",
                        "--no-emit-project", "--no-header", "--output-file", str(requirements)],
                       check=True, stdout=subprocess.DEVNULL)
        base = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        check = (base.add_local_dir(arms / "challenger", "/submission", ignore=EXCLUDE)
                 .add_local_dir(weights, "/weights", ignore=EXCLUDE))
        practice = (base.apt_install("libosmesa6")
                    .add_local_file(requirements, "/opt/engine-requirements.txt", copy=True)
                    .run_commands("mkdir -p /scratch", "python -m pip install --disable-pip-version-check "
                                  "--require-hashes --no-deps --target /opt/engine-deps "
                                  "-r /opt/engine-requirements.txt")
                    .add_local_dir(arms, "/arms", ignore=EXCLUDE)
                    .add_local_dir(weights, "/weights", ignore=EXCLUDE)
                    .add_local_dir(pack / "engine", "/pack/engine", ignore=EXCLUDE)
                    .add_local_file(pack / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM"))
        package = "/gate/evaluation/challengers/day2_camera_binding"
        for item in ("benchmark.py", "panel.py"):
            practice = practice.add_local_file(HERE / item, f"{package}/{item}")
        if release_check:
            practice = (practice.add_local_dir(arms / "challenger", "/submission", ignore=EXCLUDE)
                        .add_local_file(HERE / "http_gate.py", f"{package}/http_gate.py"))
        env = dict(PYTHONPATH="/gate:/pack/engine:/opt/engine-deps", RC_ENGINE_DIR="/pack/engine",
                   RC_WEIGHTS_DIR="/weights", PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="osmesa",
                   PYOPENGL_PLATFORM="osmesa", RC_SAFETY_STOP="enforce", RC_RENDER_OFFSAMPLES="0",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", LP_NUM_THREADS="2")

        def sandbox(stem, image, argv, env=None):
            start = monotonic()
            sb = modal.Sandbox.create(*argv, app=app, image=image, cpu=CPU, memory=MEMORY,
                                      timeout=TIMEOUT, block_network=True, env=env)
            try:
                try:
                    sb.wait(raise_on_termination=False)
                except modal.exception.SandboxTimeoutError:
                    pass  # Persist the output and the failing return code below.
                stdout, stderr = sb.stdout.read(), sb.stderr.read()
                (output / f"{stem}.stdout").write_text(stdout)
                (output / f"{stem}.stderr").write_text(stderr)
                if sb.returncode:
                    raise RuntimeError(f"{stem} ({sb.object_id}): {stderr[-2600:]}")
                return stdout
            finally:
                meta = dict(sandbox=sb.object_id, exit=sb.returncode, client_wall_s=round(monotonic()-start, 3))
                (output / f"{stem}.usage.json").write_text(json.dumps(meta, indent=2) + "\n")
                sb.terminate()

        launch["app"] = app.app_id
        (output / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
        sandbox("selftest", check, [PY, "-I", "-c", SELFTEST])
        print("Exact-export offline AMD64 self-test passed", flush=True)
        practice.build(app)
        if release_check:
            module = "evaluation.challengers.day2_camera_binding.http_gate"
            stdout = sandbox("http", practice, [PY, "-u", "-m", module], env)
            result = json.loads(stdout)
            (output / "http.json").write_text(json.dumps(result, indent=2) + "\n")
            return

        def shard(arm, seed):
            stem = f"{arm}-{seed}"
            cmd = (f"{PY} -u -m evaluation.challengers.day2_camera_binding.benchmark "
                   f"/arms/{arm} /scratch/result --bank portability --seed {seed}"
                   " && printf 'REPORT_JSON\\n' && cat /scratch/result/report.json")
            stdout = sandbox(stem, practice, ["/bin/sh", "-c", cmd], env)
            report = json.loads(stdout.rsplit("REPORT_JSON\n", 1)[1])
            (output / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
            print("Completed", stem, flush=True)

        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(shard, arm, selected) for arm in ARMS for selected in seeds]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "weights", "arms", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--release-check", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    main(**vars(parser.parse_args()))
