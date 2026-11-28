"""Run the frozen panel in bounded CPU-only sandboxes in the team's main Modal environment."""

import argparse
import json
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from identity import tree

HERE = Path(__file__).resolve().parent

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
CAP = 720
CPU = 2
MEMORY = 4096
CONCURRENCY = 6


def main(pack, weights, custody, output, previous=None):
    freeze = json.loads((HERE / "pins.json").read_text())
    configured = json.loads(
        (HERE.parents[1] / "configs/participant_pack.json").read_text()
    )
    assert (
        (pack / "PUBLISHED_FROM").read_text().strip()
        == freeze["pack"]
        == configured["published_from"]
    )
    assert (
        tree(pack / "engine") == freeze["engine"] and tree(weights) == freeze["weights"]
    )
    output.mkdir(parents=True, exist_ok=False)
    name = "dex16-proxy-a-" + uuid.uuid4().hex[:10]
    app = modal.App(name)
    with tempfile.TemporaryDirectory() as temp, app.run(environment_name="main"):
        temp = Path(temp)
        bank = json.loads((custody / "A.json").read_text())
        assert bank["split"] == "A"
        for arm, pin in freeze["arms"].items():
            assert tree(custody / "arms" / arm) == pin
        req = temp / "requirements.txt"
        subprocess.run(
            [
                "uv",
                "export",
                "--project",
                str(pack / "engine"),
                "--frozen",
                "--no-dev",
                "--no-emit-project",
                "--no-header",
                "--output-file",
                str(req),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        base = modal.Image.from_registry(
            IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
        )
        image = (
            base.apt_install("libosmesa6")
            .add_local_file(req, "/opt/engine-requirements.txt", copy=True)
            .run_commands(
                "mkdir -p /scratch/tmp /scratch/home",
                "python -m pip install --disable-pip-version-check --require-hashes --no-deps "
                "--target /opt/engine-deps -r /opt/engine-requirements.txt",
            )
            .add_local_dir(custody / "arms", "/arms")
            .add_local_dir(weights, "/weights")
            .add_local_dir(
                pack / "engine", "/pack/engine", ignore=["**/__pycache__/**"]
            )
            .add_local_file(pack / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM")
            .add_local_dir(
                pack / "starter/rc_sdk/rc_sdk",
                "/sdk/rc_sdk",
                ignore=["**/__pycache__/**"],
            )
        )
        image = image.add_local_file(custody / "A.json", "/gate/A.json")
        for f in ("worker.py", "identity.py", "commitments.json", "pins.json"):
            image = image.add_local_file(HERE / f, "/gate/" + f)
        image.build(app)
        meta = {
            "run": name,
            "app": app.app_id,
            "image": image.object_id,
            "base": IMAGE,
            "cpu": CPU,
            "memory_mib": MEMORY,
            "gpu": 0,
            "timeout_s": CAP,
            "concurrency": CONCURRENCY,
            "team_git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
            ).strip(),
        }
        (output / "launch.json").write_text(json.dumps(meta, indent=2))

        def shard(key):
            arm, layout, variant = key
            if previous and (previous / f"{arm}-{layout}-{variant}.json").exists():
                return
            start = time.monotonic()
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "/gate/worker.py",
                arm,
                str(layout),
                str(variant),
                app=app,
                image=image,
                cpu=CPU,
                memory=MEMORY,
                timeout=CAP,
                block_network=True,
                env={
                    "PYTHONPATH": "/pack/engine:/opt/engine-deps:/sdk",
                    "RC_ENGINE_DIR": "/pack/engine",
                    "RC_WEIGHTS_DIR": "/weights",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "MUJOCO_GL": "osmesa",
                    "PYOPENGL_PLATFORM": "osmesa",
                    "RC_SAFETY_STOP": "enforce",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "LP_NUM_THREADS": "2",
                },
            )
            stem = output / f"{arm}-{layout}-{variant}"
            try:
                sb.wait(raise_on_termination=False)
                stdout, stderr = sb.stdout.read(), sb.stderr.read()
                if sb.returncode:
                    stem.with_suffix(".error").write_text(stderr[-4000:])
                    return
                try:
                    row = json.loads(stdout.strip().splitlines()[-1])
                except (IndexError, ValueError):
                    stem.with_suffix(".error").write_text(
                        "Incomplete terminal record from stdout"
                    )
                    return
                stem.with_suffix(".json").write_text(json.dumps(row, indent=2))
            finally:
                sb.terminate()
                stem.with_suffix(".usage").write_text(
                    json.dumps(
                        {
                            "sandbox": sb.object_id,
                            "exit": sb.returncode,
                            "client_wall_s": round(time.monotonic() - start, 3),
                        }
                    )
                )
            print("completed", key, flush=True)

        keys = [
            (arm, i, v)
            for i in range(len(bank["parents"]))
            for v in range(len(bank["parents"][i]["cases"]))
            for arm in list(freeze["arms"])[:: 1 if (i + v) % 2 == 0 else -1]
        ]
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            list(pool.map(shard, keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("pack", "weights", "custody", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    main(args.pack, args.weights, args.custody, args.output, args.previous)
