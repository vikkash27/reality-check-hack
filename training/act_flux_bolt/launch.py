"""Stage pinned sources outside the checkout and run in the offline participant image."""

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal

from .spec import GUARD, NATIVE, PLAIN

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOLUME = "reality-check-flux3-pilot"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def stage(folder, native_source, bundle):
    def add(rev, src, dest=None):
        p = folder / (dest or src)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(git("show", rev + ":" + src))

    for name in ("__init__.py", "spec.py", "model.py", "fit.py", "parents.json"):
        add(PLAIN, "training/act_bolt/" + name)
    add(PLAIN, "training/__init__.py")
    add(NATIVE, "training/nut_perception/native.py", "native_flux_reference.py")
    for src, expected in json.loads(
        (ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json").read_bytes()
    ).items():
        if src.startswith("flux_action/"):
            payload = (native_source / src).read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("Native source mismatch: " + src)
            path = folder / src
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(payload)
    for path in (ROOT / "training/act_flux_bolt").glob("*.py"):
        add("HEAD", "training/act_flux_bolt/" + path.name)
    add(GUARD, "evaluation/challengers/act_bolt/participant.py")
    champion = json.loads(
        git("show", GUARD + ":evaluation/challengers/act_bolt/panel.json")
    )["champion"]
    for name in (
        "challenger.py",
        "clipped_tray.py",
        "kinematics.py",
        "parameters.py",
        "registration.py",
        "tray.py",
        "vision.py",
        "fixture/__init__.py",
        "fixture/perception.py",
        "bolt_transport/__init__.py",
        "bolt_transport/controller.py",
        "bolt_transport/pose.py",
        "ATTRIBUTION.md",
    ):
        add(champion, name)
    pins = json.loads(
        git("show", "03d8ec5:evaluation/evidence/run88-handoff/hf-pins.json")
    )["source_files"]
    for name in ("config.json", "calibration.npz"):
        data = (bundle / "weights/geometry" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != pins[name]:
            raise ValueError("Geometry calibration mismatch")
        dest = folder / "calibration" / name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
    shutil.copytree(
        ROOT / "examples",
        folder / "examples",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in ("selftest.py", "make_example_weights.py"):
        add(PLAIN, "scripts/" + name)
    shutil.copytree(ROOT / "scripts/sample_obs", folder / "scripts/sample_obs")
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "contract": "v0",
                "entry_point": "training.act_flux_bolt.participant:Participant",
            }
        )
    )


def launch(args):
    code = git("rev-parse", "HEAD").decode().strip()
    evidence = args.receipt
    evidence.mkdir(exist_ok=False, parents=True)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with (
        tempfile.TemporaryDirectory() as temp,
        modal.enable_output(),
        modal.App("dex12-act-flux-" + args.stage).run(environment_name="main") as app,
    ):
        folder = Path(temp)
        stage(folder, args.native_source, args.bundle)
        image = modal.Image.from_registry(
            IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
        ).add_local_dir(folder, "/team")
        image.build(app)
        serving = args.stage == "serve"
        token = secrets.token_urlsafe(32) if serving else None
        command = [
            "/opt/venv/bin/python",
            "-u",
            "-m",
            "training.act_flux_bolt." + args.stage,
        ]
        if args.after:
            command = [
                "/bin/sh",
                "-ec",
                'while [ ! -e /tmp/dex12-input-ready ]; do sleep 2; done; exec "$@"',
                "run",
                *command,
            ]
        sb = modal.Sandbox.create(
            *command,
            app=app,
            image=image,
            workdir="/team",
            timeout=10800,
            gpu="RTX-PRO-6000",
            cpu=2,
            memory=32768,
            block_network=not serving,
            encrypted_ports=[8080] if serving else [],
            outbound_cidr_allowlist=[] if serving else None,
            volumes={"/volume": volume},
            env={
                **({"BRIDGE_TOKEN": token} if serving else {}),
                "PYTHONPATH": "/team",
                "F3_NATTEN_BACKEND": "flex-fna",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        receipt = {
            "app": app.app_id,
            "sandbox": sb.object_id,
            "image": IMAGE,
            "modal_image": image.object_id,
            "code": code,
            "stage": args.stage,
            "started": time.time(),
        }
        (evidence / "launch.json").write_text(json.dumps(receipt, indent=2))
        print(receipt, flush=True)
        if args.after:
            # Queue GPU availability in parallel; only open the new snapshot after its producer exits.
            deadline = time.monotonic() + 7000
            while time.monotonic() < deadline:
                upstream = (
                    json.loads(args.after.read_bytes()) if args.after.exists() else {}
                )
                if "exit" in upstream:
                    if upstream["exit"]:
                        sb.terminate()
                        raise RuntimeError("Upstream stage failed")
                    break
                time.sleep(5)
            else:
                sb.terminate()
                raise TimeoutError("Input stage incomplete")
            sb.reload_volumes()
            proc = sb.exec("touch", "/tmp/dex12-input-ready")
            if proc.wait():
                raise RuntimeError("Could not signal input readiness")
        for line in sb.stdout:
            print(line, end="", flush=True)
            if serving and line.startswith("READY "):
                info = {
                    "url": sb.tunnels()[8080].url,
                    "token": token,
                    "model_sha256": line.strip().split()[1],
                }
                dst = Path("/private/tmp/dex12-act-flux-bridge.json")
                with os.fdopen(
                    os.open(
                        dst.with_suffix(".partial"),
                        os.O_EXCL | os.O_CREAT | os.O_WRONLY,
                        0o600,
                    ),
                    "w",
                ) as stream:
                    json.dump(info, stream)
                dst.with_suffix(".partial").replace(dst)
        sb.wait(raise_on_termination=False)
        print(sb.stderr.read(), flush=True)
        receipt.update(exit=sb.returncode, finished=time.time())
        (evidence / "launch.json").write_text(json.dumps(receipt, indent=2))
        if sb.returncode:
            raise SystemExit(sb.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cache", "fit", "serve"))
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--after", type=Path)
    launch(parser.parse_args())
