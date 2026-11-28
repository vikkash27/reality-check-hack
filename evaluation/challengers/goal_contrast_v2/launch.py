"""Run the frozen panel in bounded CPU-only sandboxes in the team's main Modal environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import modal

from export import build, HERE
from identity import tree

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
CAP = 720
CPU = 2
MEMORY = 4096
CONCURRENCY = 6


def main(pack, weights, output):
    freeze = json.loads((HERE / "freeze.json").read_text())
    configured = json.loads((HERE.parents[2] / "configs/participant_pack.json").read_text())
    assert (pack / "PUBLISHED_FROM").read_text().strip() == freeze["pack"] == configured["published_from"]
    assert tree(pack / "engine") == freeze["engine"] and tree(weights) == freeze["weights"]
    output.mkdir(parents=True)
    name = "dex16-contrast-" + uuid.uuid4().hex[:10]
    app = modal.App(name)
    with tempfile.TemporaryDirectory() as temp, modal.enable_output(), app.run(environment_name="main"):
        temp = Path(temp)
        build(temp / "arms")
        for arm, pin in freeze["arms"].items():
            assert tree(temp / "arms" / arm) == pin
        req = temp / "requirements.txt"
        subprocess.run(["uv", "export", "--project", str(pack / "engine"), "--frozen", "--no-dev",
                        "--no-emit-project", "--no-header", "--output-file", str(req)],
                       check=True, stdout=subprocess.DEVNULL)
        base = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        image = (base.apt_install("libosmesa6")
                 .add_local_file(req, "/opt/engine-requirements.txt", copy=True)
                 .run_commands("mkdir -p /scratch/tmp /scratch/home",
                               "python -m pip install --disable-pip-version-check --require-hashes --no-deps "
                               "--target /opt/engine-deps -r /opt/engine-requirements.txt")
                 .add_local_dir(temp / "arms", "/arms")
                 .add_local_dir(weights, "/weights")
                 .add_local_dir(pack / "engine", "/pack/engine", ignore=["**/__pycache__/**"])
                 .add_local_file(pack / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM")
                 .add_local_dir(pack / "starter/rc_sdk/rc_sdk", "/sdk/rc_sdk", ignore=["**/__pycache__/**"]))
        for f in ("worker.py", "identity.py", "panel.py", "freeze.json"):
            image = image.add_local_file(HERE / f, "/gate/" + f)
        image.build(app)
        meta = dict(run=name, app=app.app_id, image=image.object_id, base=IMAGE, cpu=CPU, memory_mib=MEMORY,
                    gpu=0, timeout_s=CAP, concurrency=CONCURRENCY, team_git=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip())
        (output / "launch.json").write_text(json.dumps(meta, indent=2))
        def shard(key):
            arm, layout, variant = key
            start = time.monotonic()
            sb = modal.Sandbox.create("/opt/venv/bin/python", "-u", "/gate/worker.py", arm, "/arms/"+arm,
                    str(layout), str(variant), app=app, image=image, cpu=CPU, memory=MEMORY, timeout=CAP,
                    block_network=True, env=dict(PYTHONPATH="/pack/engine:/opt/engine-deps:/sdk",
                    RC_ENGINE_DIR="/pack/engine", RC_WEIGHTS_DIR="/weights", PYTHONDONTWRITEBYTECODE="1",
                    MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", RC_SAFETY_STOP="enforce",
                    OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", LP_NUM_THREADS="2"))
            stem = output / f"{arm}-{layout}-{variant}"
            try:
                sb.wait(raise_on_termination=False)
                stdout, stderr = sb.stdout.read(), sb.stderr.read()
                if sb.returncode:
                    raise RuntimeError(f"{sb.object_id}: {stderr[-3000:]}")
                row = json.loads(stdout.strip().splitlines()[-1])
                stem.with_suffix(".json").write_text(json.dumps(row, indent=2))
            finally:
                sb.terminate()
                stem.with_suffix(".usage").write_text(json.dumps(dict(sandbox=sb.object_id, exit=sb.returncode,
                    client_wall_s=round(time.monotonic()-start, 3))))
            print("completed", key, flush=True)

        keys = [(arm, i, v) for i in range(len(freeze["parents"])) for v in (0, 1) for arm in freeze["arms"]]
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            list(pool.map(shard, keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("pack", "weights", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    main(args.pack, args.weights, args.output)
