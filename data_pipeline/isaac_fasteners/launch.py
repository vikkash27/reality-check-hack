"""Launch one bounded Isaac Sim render shard on a team Modal GPU."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import signal
from time import monotonic
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import modal

from infra.modal.isaac_probe_sim import IMAGE

TIMEOUT = 420
STAGING_DEADLINE = 480
ROOT = "/tmp/rc-workcell"
ICD = b'{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}'
EGL = b'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(pack, worker):
    manifest = (pack / "manifest.json").read_bytes()
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        for name, digest in json.loads(manifest)["files"].items():
            if Path(name).name != name:
                raise ValueError(f"Nonflat render input: {name}")
            blob = (pack / name).read_bytes()
            if sha(blob) != digest:
                raise ValueError(f"Input checksum mismatch: {name}")
            z.writestr(name, blob)
        z.writestr("manifest.json", manifest)
        z.writestr("worker.py", worker)
    return buffer.getvalue(), sha(manifest)


def during_start(signum, frame):
    raise TimeoutError("Modal did not start and stage the render shard within eight minutes")


def run(pack, output, gpu, region):
    worker = Path(__file__).with_name("render_worker.py").read_bytes()
    payload, manifest_sha = archive(pack, worker)
    output.mkdir(parents=True, exist_ok=False)
    name = "rc-isaac-fastener-" + uuid4().hex[:10]
    app = modal.App(name)
    image = modal.Image.from_registry(IMAGE, add_python="3.12",
                                      setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    result = dict(name=name, image=IMAGE, gpu=gpu, region=region, cpu=6, memory_mib=32768,
                  timeout_s=TIMEOUT, worker_sha256=sha(worker), manifest_sha256=manifest_sha, events=[])

    def save():
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")

    with modal.enable_output(), app.run(environment_name="main"):
        result["app_id"] = app.app_id
        save()
        image.build(app)
        result["modal_image"] = image.object_id
        start = monotonic()
        sandbox = modal.Sandbox.create("sleep", str(TIMEOUT), name=name, app=app, image=image, timeout=TIMEOUT,
                                      gpu=gpu, region=region, cpu=6, memory=32768,
                                      env={"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES",
                                           "NVIDIA_DRIVER_CAPABILITIES": "all", "VK_ICD_FILENAMES": "/tmp/icd.json",
                                           "__EGL_VENDOR_LIBRARY_FILENAMES": "/tmp/egl.json"})
        result["sandbox_id"] = sandbox.object_id
        save()
        try:
            previous = signal.signal(signal.SIGALRM, during_start)
            signal.alarm(STAGING_DEADLINE)
            try:
                sandbox.filesystem.write_bytes(payload, "/tmp/cell.zip")
                sandbox.filesystem.write_bytes(ICD, "/tmp/icd.json")
                sandbox.filesystem.write_bytes(EGL, "/tmp/egl.json")
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
            command = (f"set -eu; chmod 644 /tmp/icd.json /tmp/egl.json; mkdir {ROOT}; "
                       f"python -m zipfile -e /tmp/cell.zip {ROOT}; chown -R isaac-sim {ROOT}; "
                       f"cd /isaac-sim; exec runuser -u isaac-sim -- env -u PYTHONPATH -u VIRTUAL_ENV "
                       f"/isaac-sim/python.sh {ROOT}/worker.py 2>&1")
            process = sandbox.exec("bash", "-c", command, timeout=TIMEOUT - 5)
            with (output / "kit.log").open("w") as log:
                pending = ""
                for block in process.stdout:
                    log.write(block)
                    log.flush()
                    pending += block
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        if line.startswith("WORKCELL "):
                            event = json.loads(line.removeprefix("WORKCELL "))
                            result["events"].append(event)
                            print(event, flush=True)
                            save()
            process.wait()
            result["exit_code"] = process.returncode
            if process.returncode or not any(e["event"] == "complete" for e in result["events"]):
                raise RuntimeError(f"Isaac renderer failed: inspect {output / 'kit.log'}")
            samples = sandbox.filesystem.read_bytes(ROOT + "/samples.zip")
            (output / "samples.zip").write_bytes(samples)
            result["samples_zip_sha256"] = sha(samples)
        finally:
            sandbox.terminate()
            result["create_to_terminate_s"] = monotonic() - start
            save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", choices=("L40S", "RTX-PRO-6000", "L4"), default="L40S")
    parser.add_argument("--region")
    parser.add_argument("--accept-nvidia-license", required=True, action="store_true")
    args = parser.parse_args()
    run(args.pack, args.out, args.gpu, args.region)
