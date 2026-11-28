"""Launch one isolated FLUX fit with a bounded RTX PRO 6000 allocation and collect evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import uuid

from infra.modal.flux_pilot import GPU, ROOT, UPSTREAM, save
from infra.modal.stage_flux import REVISION, VOLUME
from training.modal_pilot import PINNED_POLICY_IMAGE
from training.playground_fit_data import check_groups, sha256


def launch(upstream, inputs, output_root, epochs=4, timeout=550, *, calibrate_from=None):
    import modal
    if not 1 <= epochs <= 6 or not 1 <= timeout <= 600:
        raise ValueError("Use 1–6 epochs and at most 600 seconds")
    windows = []
    for root in inputs:
        manifest = json.loads((root / "manifest.json").read_text())
        for row in manifest["windows"]:
            path = root / row["file"]
            if path.parent != root or sha256(path) != row["sha256"]:
                raise ValueError(f"Window digest mismatch: {path}")
            windows.append(row)
    check_groups(windows)
    if len({r["file"] for r in windows}) != len(windows):
        raise ValueError("Duplicate sample in inputs")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    if not any(e.path.endswith("/inventory.json") for e in volume.listdir(f"models/{REVISION}")):
        raise ValueError("Pinned base not staged")
    if calibrate_from and (Path(calibrate_from).name != calibrate_from or len(inputs) != 1):
        raise ValueError("Calibration requires one prepared panel and the basename of a prior volume run")
    prefix = "calibration-" if calibrate_from else "playground-"
    run_id = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    local = output_root / run_id
    local.mkdir(parents=True, exist_ok=False)
    remote = f"runs/{run_id}"
    print(f"Evidence {local}; checkpoint /flux/{remote}", flush=True)
    files = ("training/playground_fit.py", "training/playground_fit_data.py", "training/flux_pilot_step.py",
             "training/modal_pilot.py", "data_pipeline/command_labels.py", "infra/modal/playground_fit.py")
    if calibrate_from:
        files = ("training/playground_fit_calibration.py", "training/playground_fit_calibration_data.py", *files)
    record = {"run_id": run_id, "volume": VOLUME, "checkpoint": "/flux/" + remote, "image": PINNED_POLICY_IMAGE,
              "input_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              "sources_sha256": {f: sha256(ROOT / f) for f in files}, "base": REVISION, "upstream": UPSTREAM,
              "inputs": [sha256(root / "manifest.json") for root in inputs], "epochs": epochs, "timeout_s": timeout,
              "gpu": GPU, "cpu": 4, "memory_mib": 65536, "network_blocked": True}
    if calibrate_from:
        del record["epochs"]
        record["calibrated_from"] = calibrate_from
    save(local / "launch.json", record)
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.check_output(["git", "-C", str(upstream), "archive", UPSTREAM, "src/flux_action"])
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(tmp, filter="data")
        image = modal.Image.from_registry(PINNED_POLICY_IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        image = image.add_local_dir(Path(tmp) / "src", "/upstream")
        for f in files[:-1]:
            image = image.add_local_file(ROOT / f, "/team/" + f)
        args = []
        for i, root in enumerate(inputs):
            dest = f"/inputs/part-{i}"
            image = image.add_local_dir(root, dest)
            args.extend(["--input", dest])
        with modal.App("reality-check-playground-fit").run(environment_name="main") as app:
            module = "training.playground_fit"
            settings = ["--epochs", str(epochs)]
            if calibrate_from:
                module = "training.playground_fit_calibration"
                settings = ["--v1", "/flux/runs/" + calibrate_from]
            sandbox = modal.Sandbox.create(
                "/opt/venv/bin/python", "-u", "-m", module, *args,
                "--weights-dir", f"/flux/models/{REVISION}", "--output", "/flux/" + remote,
                *settings, app=app, image=image, gpu=GPU, cpu=4, memory=65536,
                volumes={"/flux": volume}, timeout=timeout, block_network=True,
                env={"PYTHONPATH": "/team:/upstream", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                     "HOME": "/tmp", "F3_NATTEN_BACKEND": "flex-fna", "PYTHONDONTWRITEBYTECODE": "1"})
            start = time.monotonic()
            try:
                record.update(sandbox_id=sandbox.object_id, app_id=app.app_id)
                save(local / "launch.json", record)
                with (local / "stdout.log").open("w") as stream:
                    for line in sandbox.stdout:
                        stream.write(line)
                        stream.flush()
                        print(line, end="", flush=True)
                sandbox.wait(raise_on_termination=False)
                errors = sandbox.stderr.read()
                (local / "stderr.log").write_text(errors)
                record["exit_code"] = sandbox.returncode
                if sandbox.returncode:
                    print(errors[-5000:], flush=True)
            finally:
                sandbox.terminate()
                record["elapsed_s"] = round(time.monotonic() - start, 2)
                save(local / "launch.json", record)
    if record["exit_code"] == 0:
        for entry in volume.listdir(remote):
            (local / Path(entry.path).name).write_bytes(b"".join(volume.read_file(entry.path)))
        if not (local / "report.json").is_file():
            raise RuntimeError("Worker exited without a completion report")
    return record["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=550)
    parser.add_argument("--calibrate-from", help="Prior volume run ID for fixed-Euler calibration on frozen panels")
    args = parser.parse_args()
    raise SystemExit(launch(args.upstream, args.input, args.output_root, args.epochs, args.timeout,
                            calibrate_from=args.calibrate_from))
