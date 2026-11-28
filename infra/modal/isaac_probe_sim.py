"""Run an explicitly authorised, bounded Isaac Sim 6.2 headless camera test on one L40S."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import signal
import time
import uuid

import modal

IMAGE = "nvcr.io/nvidia/isaac-sim@sha256:bcb96e0b87c28ad446a2a6a2f0fdb7d82b9867f18b96a94c796912c61f07337f"
DEFAULT_BOLT = Path.home() / "Downloads/reality-check-practice/engine/rc_engine/assets/fasteners/bolt_m30x100.obj"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bolt", type=Path, default=DEFAULT_BOLT)
    parser.add_argument("--accept-nvidia-license", required=True, action="store_true")
    parser.add_argument("--gpu-timeout", type=int, default=350, choices=range(60, 481), metavar="60..480")
    args = parser.parse_args()
    worker = Path(__file__).with_name("isaac_probe_sim_worker.py")
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    args.out.mkdir(parents=True)
    name = "rc-isaac-sim-" + uuid.uuid4().hex[:10]
    app = modal.App(name)
    image = modal.Image.from_registry(IMAGE, add_python="3.12", setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    record = dict(name=name, image=IMAGE, gpu="L40S", timeout_s=args.gpu_timeout, cpu=6, memory_mib=32768,
                  worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
                  bolt_sha256=hashlib.sha256(args.bolt.read_bytes()).hexdigest(), events=[])
    def save():
        (args.out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    def stop(*unused):
        raise TimeoutError("CPU preparation exceeded 330 seconds")
    with modal.enable_output(), app.run(environment_name="main"):
        record["app_id"] = app.app_id
        save()
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(330)
        try:
            image.build(app)
        finally:
            signal.alarm(0)
        record["modal_image"] = image.object_id
        gpu_start = time.monotonic()
        sb = modal.Sandbox.create("sleep", str(args.gpu_timeout), app=app, name=name, image=image,
                                  gpu="L40S", cpu=6, memory=32768, timeout=args.gpu_timeout,
                                  env={"ACCEPT_EULA":"Y", "OMNI_KIT_ACCEPT_EULA":"YES", "NVIDIA_DRIVER_CAPABILITIES":"all",
                                       "VK_ICD_FILENAMES":"/tmp/rc-nvidia-icd.json",
                                       "__EGL_VENDOR_LIBRARY_FILENAMES":"/tmp/rc-egl-vendor.json"})
        record["sandbox_id"] = sb.object_id
        save()
        try:
            assets = {"/tmp/rc-worker.py":worker.read_bytes(), "/tmp/rc-bolt.obj":args.bolt.read_bytes(),
                      "/tmp/rc-nvidia-icd.json":b'{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}',
                      "/tmp/rc-egl-vendor.json":b'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'}
            for path, content in assets.items():
                sb.filesystem.write_bytes(content, path)
            command = ('set -eu; chmod 644 /tmp/rc-worker.py /tmp/rc-bolt.obj /tmp/rc-*.json; '
                       'cd /isaac-sim; exec runuser -u isaac-sim -- env -u PYTHONPATH -u VIRTUAL_ENV '
                       '/isaac-sim/python.sh /tmp/rc-worker.py 2>&1')
            proc = sb.exec("bash", "-c", command, timeout=args.gpu_timeout-5)
            tail = deque(maxlen=50)
            with (args.out / "kit.log").open("w") as log:
                pending = ""
                for block in proc.stdout:
                    log.write(block)
                    log.flush()
                    pending += block
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        tail.append(line)
                        if line.startswith("PILOT "):
                            event = json.loads(line[6:])
                            print(json.dumps(event), flush=True)
                            record["events"].append(event)
                            save()
            proc.wait()
            record["exit_code"] = proc.returncode
            if any(e.get("event") == "measurement" for e in record["events"]):
                (args.out / "capture.png").write_bytes(sb.filesystem.read_bytes("/tmp/rc-capture.png"))
            if proc.returncode:
                record["last_log_lines"] = list(tail)
        finally:
            sb.terminate()
            record["client_create_to_cleanup_s"] = time.monotonic()-gpu_start
            save()
    if not any(e["event"] == "completed" for e in record["events"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
