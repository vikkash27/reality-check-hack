"""One CPU-only Modal sandbox per matched family/route, clean process per arm."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from export import BASE, HERE, export
from panel import cases

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
CALIBRATION = {
    "config.json": "1b26003df8de81bf0759dc4ce33142e23464eaf5350ada084bf5274695da6ef5",
    "calibration.npz": "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    assert (args.pack / "PUBLISHED_FROM").read_text().strip() == PACK
    assert all(sha(args.weights / k) == v for k, v in CALIBRATION.items())
    with (
        tempfile.TemporaryDirectory() as tmp,
        modal.enable_output(),
        modal.App("dex13-m16-cpu").run(environment_name="main") as app,
    ):
        tmp = Path(tmp)
        im = modal.Image.from_registry(
            IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
        ).apt_install("libosmesa6")
        im = im.add_local_dir(
            args.pack / "engine/rc_engine",
            "/pack/engine/rc_engine",
            ignore=["**/__pycache__/**"],
        )
        im = im.add_local_file(args.pack / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM")
        im = im.add_local_dir(
            args.pack / "starter/rc_sdk/rc_sdk",
            "/sdk/rc_sdk",
            ignore=["**/__pycache__/**"],
        )
        for k in CALIBRATION:
            im = im.add_local_file(args.weights / k, "/weights/" + k)
        for arm in ("base", "candidate"):
            export(tmp / arm, arm == "candidate")
            im = im.add_local_dir(tmp / arm, "/" + arm)
        im = im.add_local_file(HERE / "episode.py", "/episode.py")
        im.build(app)
        meta = {
            "app": app.app_id,
            "image": im.object_id,
            "policy_image": IMAGE,
            "base": BASE,
            "pack": PACK,
            "git": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "sha256": {p.name: sha(p) for p in HERE.glob("*.py")},
            "calibration": CALIBRATION,
            "panel": args.panel,
            "cpu": 2,
            "memory_mib": 4096,
        }
        (args.out / "launch.json").write_text(json.dumps(meta, indent=2) + "\n")

        # Stagger actual creation calls, including workers reused for later cases.
        dispatch_lock = threading.Lock()
        previous_create = 0.0

        def work(case):
            nonlocal previous_create
            with dispatch_lock:
                time.sleep(max(0.0, 0.55 - (time.monotonic() - previous_create)))
                previous_create = time.monotonic()
            route, seed, room, yaw = case
            command = ["-u", "/episode.py", "/base", route, str(seed), room, str(yaw)]
            sb = modal.Sandbox.create(
                "/bin/sleep",
                "900",
                app=app,
                image=im,
                cpu=2,
                memory=4096,
                timeout=900,
                block_network=True,
                env={
                    "RC_ENGINE_DIR": "/pack/engine",
                    "PYTHONPATH": "/sdk",
                    "MUJOCO_GL": "osmesa",
                    "PYOPENGL_PLATFORM": "osmesa",
                    "OPENBLAS_NUM_THREADS": "1",
                    "LP_NUM_THREADS": "2",
                    "OMP_NUM_THREADS": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            pair = {"sandbox": sb.object_id}
            try:
                for arm in ("base", "candidate"):
                    command[2] = "/" + arm
                    proc = sb.exec("/opt/venv/bin/python", *command)
                    out, err = proc.stdout.read(), proc.stderr.read()
                    if proc.wait() != 0:
                        raise RuntimeError(f"{case} {arm}: {err[-2000:]} {out[-500:]}")
                    pair[arm] = json.loads(out)
                for k in ("state", "images", "instruction"):
                    if pair["base"][k] != pair["candidate"][k]:
                        raise RuntimeError(f"{case} mismatched {k}")
                (args.out / f"{seed}-{route}.json").write_text(json.dumps(pair) + "\n")
                print(
                    case, pair["base"]["score"], pair["candidate"]["score"], flush=True
                )
            finally:
                sb.terminate()

        with ThreadPoolExecutor(
            max_workers=12 if args.panel == "leaning" else 24
        ) as pool:
            list(pool.map(work, cases(args.panel)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", choices=("development", "fresh", "leaning", "depth"))
    for name in ("pack", "weights", "out"):
        cli.add_argument(name, type=Path)
    main(cli.parse_args())
