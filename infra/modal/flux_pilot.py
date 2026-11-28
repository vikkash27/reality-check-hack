"""Run a single offline FLUX update on one audited window in the published amd64 image."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import uuid

from infra.modal.stage_flux import REVISION, VOLUME
from training.modal_pilot import PINNED_POLICY_IMAGE

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
GPU = "RTX-PRO-6000"
TIMEOUT = 600


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def launch(upstream: Path, window: Path, root: Path) -> int:
    import modal
    window_hash = hashlib.sha256(window.read_bytes()).hexdigest()
    metadata = json.loads(window.with_name("provenance.json").read_text())
    if window_hash != metadata.get("npz_sha256"):
        raise ValueError("Window does not match its provenance")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    snapshot = f"models/{REVISION}"
    if not any(entry.path.endswith("/inventory.json") for entry in volume.listdir(snapshot)):
        raise ValueError("Stage and verify the pinned base snapshot before allocating a GPU")

    run_id = "ur12e-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    output = root / run_id
    output.mkdir(parents=True, exist_ok=False)
    print(f"Run evidence: {output}", flush=True)
    worker = ROOT / "training" / "flux_pilot_step.py"
    record = {"run_id": run_id, "gpu": GPU, "timeout_s": TIMEOUT, "image": PINNED_POLICY_IMAGE,
              "base_revision": REVISION, "upstream_revision": UPSTREAM, "window_sha256": window_hash,
              "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(), "volume": VOLUME,
              "output": f"runs/{run_id}", "state": "preparing"}
    save(output / "launch.json", record)
    with tempfile.TemporaryDirectory() as temp:
        staging = Path(temp)
        archive = subprocess.check_output(["git", "-C", str(upstream), "archive", UPSTREAM, "src/flux_action"])
        tar_path = staging / "upstream.tar"
        tar_path.write_bytes(archive)
        with tarfile.open(tar_path) as source:
            source.extractall(staging, filter="data")
        image = (modal.Image.from_registry(PINNED_POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
                 .add_local_dir(staging / "src", "/upstream")
                 .add_local_dir(ROOT / "training", "/team/training", ignore=["**/__pycache__/**", "*.pyc"])
                 .add_local_dir(ROOT / "policy", "/team/policy", ignore=["**/__pycache__/**", "*.pyc"])
                 .add_local_file(window, "/inputs/window.npz")
                 .add_local_file(window.with_name("provenance.json"), "/inputs/provenance.json"))
        with modal.App("reality-check-flux-pilot").run(environment_name="main") as app:
            sandbox = modal.Sandbox.create(
                "/opt/venv/bin/python", "-u", "-m", "training.flux_pilot_step",
                "--weights-dir", f"/flux/{snapshot}", "--window", "/inputs/window.npz",
                "--output-dir", f"/flux/runs/{run_id}", app=app, image=image, gpu=GPU,
                cpu=4, memory=65536, timeout=TIMEOUT, block_network=True,
                volumes={"/flux": volume}, env={"PYTHONPATH": "/team:/upstream", "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1", "F3_NATTEN_BACKEND": "flex-fna",
                    "HOME": "/tmp", "TMPDIR": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"})
            started = time.monotonic()
            record.update(state="running", sandbox_id=sandbox.object_id, app_id=app.app_id)
            save(output / "launch.json", record)
            try:
                with (output / "stdout.log").open("w") as log:
                    for line in sandbox.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                sandbox.wait(raise_on_termination=False)
                errors = sandbox.stderr.read()
                (output / "stderr.log").write_text(errors)
                if sandbox.returncode:
                    print(errors[-4000:], flush=True)
                record.update(exit_code=sandbox.returncode, state="finished" if sandbox.returncode == 0 else "failed")
            finally:
                sandbox.terminate()
                record["elapsed_s"] = round(time.monotonic() - started, 2)
                save(output / "launch.json", record)
    if not record["exit_code"]:
        for entry in volume.listdir(record["output"]):
            if entry.path.endswith(".json"):
                (output / Path(entry.path).name).write_bytes(b"".join(volume.read_file(entry.path)))
    return record["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path, help="Local Git clone of black-forest-labs/flux-action")
    parser.add_argument("--window", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local/flux-pilot")
    args = parser.parse_args()
    raise SystemExit(launch(args.upstream, args.window, args.output_root))
