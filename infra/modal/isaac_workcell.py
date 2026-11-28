"""Render a prepared CPU public-task USD pack in one time-limited L40S sandbox."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import uuid
from zipfile import ZipFile

import modal

from infra.modal.isaac_probe_sim import IMAGE

GPU_TIMEOUT_S = 420
ROOT = "/tmp/rc-workcell"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--accept-nvidia-license", action="store_true", required=True)
    args = parser.parse_args()
    worker = Path(__file__).with_name("isaac_workcell_worker.py").read_bytes()
    raw_manifest = (args.pack / "manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    payload = io.BytesIO()
    with ZipFile(payload, "w") as z:
        for filename, sha in manifest["files"].items():
            if Path(filename).name != filename:
                raise ValueError("Expected flat pack")
            data = (args.pack / filename).read_bytes()
            if digest(data) != sha:
                raise ValueError(f"Pack checksum mismatch: {filename}")
            z.writestr(filename, data)
        z.writestr("manifest.json", raw_manifest)
        z.writestr("worker.py", worker)
    args.out.mkdir(parents=True, exist_ok=False)
    name = "rc-isaac-cell-" + uuid.uuid4().hex[:10]
    app = modal.App(name)
    image = modal.Image.from_registry(IMAGE, add_python="3.12", setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    result = dict(name=name, image=IMAGE, gpu="L40S", cpu=6, memory_mib=32768, timeout_s=GPU_TIMEOUT_S,
                  worker_sha256=digest(worker), manifest_sha256=digest(raw_manifest), events=[])
    def save():
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    with modal.enable_output(), app.run(environment_name="main"):
        begin = time.monotonic()
        image.build(app)
        result.update(cpu_image_build_s=time.monotonic()-begin, app_id=app.app_id, modal_image=image.object_id)
        save()
        start = time.monotonic()
        sb = modal.Sandbox.create("sleep", str(GPU_TIMEOUT_S), app=app, name=name, image=image,
                                  gpu="L40S", cpu=6, memory=32768, timeout=GPU_TIMEOUT_S,
                                  env={"ACCEPT_EULA": "Y", "OMNI_KIT_ACCEPT_EULA": "YES",
                                       "NVIDIA_DRIVER_CAPABILITIES": "all", "VK_ICD_FILENAMES": "/tmp/icd.json",
                                       "__EGL_VENDOR_LIBRARY_FILENAMES": "/tmp/egl.json"})
        try:
            result["sandbox_id"] = sb.object_id
            save()
            sb.filesystem.write_bytes(payload.getvalue(), "/tmp/cell.zip")
            sb.filesystem.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}', "/tmp/icd.json")
            sb.filesystem.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}', "/tmp/egl.json")
            command = (f"set -eu; chmod 644 /tmp/icd.json /tmp/egl.json; mkdir {ROOT}; "
                       f"python -m zipfile -e /tmp/cell.zip {ROOT}; chown -R isaac-sim {ROOT}; "
                       f"cd /isaac-sim; exec runuser -u isaac-sim -- env -u PYTHONPATH -u VIRTUAL_ENV "
                       f"/isaac-sim/python.sh {ROOT}/worker.py 2>&1")
            proc = sb.exec("bash", "-c", command, timeout=GPU_TIMEOUT_S-5)
            with (args.out / "kit.log").open("w") as log:
                pending = ""
                for chunk in proc.stdout:
                    log.write(chunk)
                    log.flush()
                    pending += chunk
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        if line.startswith("WORKCELL "):
                            event = json.loads(line[len("WORKCELL "):])
                            result["events"].append(event)
                            print({k:v for k,v in event.items() if k != "samples"}, flush=True)
                            save()
            proc.wait()
            result["exit_code"] = proc.returncode
            if proc.returncode or not any(e["event"] == "complete" for e in result["events"]):
                raise RuntimeError(f"Isaac worker failed: inspect {args.out}/kit.log")
            samples = sb.filesystem.read_bytes(ROOT + "/samples.zip")
            (args.out / "samples.zip").write_bytes(samples)
            result["samples_zip_sha256"] = digest(samples)
        finally:
            sb.terminate()
            result["create_to_terminate_s"] = time.monotonic() - start
            save()


if __name__ == "__main__":
    main()
