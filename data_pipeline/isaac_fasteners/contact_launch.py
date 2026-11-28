"""Launch one current-pack PhysX contact qualification on an allocated L40S."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    worker = Path(__file__).with_name("contact_worker.py").read_bytes()
    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        for name, digest in json.loads((args.pack / "manifest.json").read_text()).items():
            if Path(name).name != name:
                raise ValueError("Expected flat input package")
            data = (args.pack / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Input checksum changed")
            archive.writestr(name, data)
        archive.writestr("worker.py", worker)
    app = modal.App("rc-contact-" + uuid.uuid4().hex[:10])
    image = modal.Image.from_registry(IMAGE, add_python="3.12", setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    record = dict(image=IMAGE, gpu="L40S", cpu=6, memory_mib=32768, timeout_s=600,
                  worker_sha256=hashlib.sha256(worker).hexdigest(), input_manifest_sha256=hashlib.sha256((args.pack / "manifest.json").read_bytes()).hexdigest(), events=[])

    def save():
        (args.out / "run.json").write_text(json.dumps(record, indent=2)+"\n")

    with modal.enable_output(), app.run(environment_name="main"):
        image.build(app)
        record["app_id"] = app.app_id
        begin = time.monotonic()
        sandbox = modal.Sandbox.create("sleep", "600", app=app, image=image, gpu="L40S", cpu=6,
                    memory=32768, timeout=600,
                    env={"ACCEPT_EULA":"Y", "OMNI_KIT_ACCEPT_EULA":"YES", "NVIDIA_DRIVER_CAPABILITIES":"all",
                         "VK_ICD_FILENAMES":"/tmp/icd.json", "__EGL_VENDOR_LIBRARY_FILENAMES":"/tmp/egl.json"})
        record["sandbox_id"] = sandbox.object_id
        save()
        try:
            sandbox.filesystem.write_bytes(payload.getvalue(), "/tmp/contact.zip")
            sandbox.filesystem.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}', "/tmp/icd.json")
            sandbox.filesystem.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}', "/tmp/egl.json")
            command = "set -eu; chmod 644 /tmp/icd.json /tmp/egl.json; mkdir /tmp/rc-contact; python -m zipfile -e /tmp/contact.zip /tmp/rc-contact; chown -R isaac-sim /tmp/rc-contact; cd /isaac-sim; exec runuser -u isaac-sim -- env -u PYTHONPATH -u VIRTUAL_ENV /isaac-sim/python.sh /tmp/rc-contact/worker.py 2>&1"
            process = sandbox.exec("bash", "-c", command, timeout=590)
            with (args.out / "kit.log").open("w") as log:
                pending = ""
                for block in process.stdout:
                    log.write(block)
                    log.flush()
                    pending += block
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        if line.startswith("CONTACT "):
                            event = json.loads(line[8:])
                            record["events"].append(event)
                            print(event, flush=True)
                            save()
            process.wait()
            record["exit_code"] = process.returncode
            if any(event["event"] == "complete" for event in record["events"]):
                (args.out / "physx.json").write_bytes(sandbox.filesystem.read_bytes("/tmp/rc-contact/physx.json"))
        finally:
            sandbox.terminate()
            record["create_to_terminate_s"] = time.monotonic()-begin
            record["estimated_sandbox_compute_usd"] = record["create_to_terminate_s"]*(1.95+6*.1419+32*.024)/3600
            save()
    if record.get("exit_code") or not (args.out / "physx.json").exists():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
