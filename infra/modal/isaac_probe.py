"""Run a single short L40S graphics prerequisite probe. No Isaac or Omniverse installation."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import time
import uuid

import modal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    worker = Path(__file__).with_name("isaac_probe_worker.py")
    name = "rc-isaac-preflight-" + uuid.uuid4().hex[:10]
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("libvulkan1", "vulkan-tools", "libgl1", "libegl1", "libglx0")
             .pip_install("moderngl==5.12.0", "glcontext==3.0.0")
             .add_local_file(worker, "/pilot/worker.py", copy=True))
    app = modal.App(name)
    record = dict(name=name, modal_version=modal.__version__, gpu="L40S", timeout_s=180,
                  cpu=2, memory_mib=4096, worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.out.write_text(json.dumps(record, indent=2) + "\n")

    def stop_build(*unused):
        raise TimeoutError("CPU build exceeded 240 s")

    with modal.enable_output(), app.run(environment_name="main"):
        record["app_id"] = app.app_id
        save()
        started = time.monotonic()
        signal.signal(signal.SIGALRM, stop_build)
        signal.alarm(240)
        try:
            image.build(app)
        finally:
            signal.alarm(0)
        record.update(image=image.object_id, cpu_build_elapsed_s=time.monotonic() - started)
        save()
        started = time.monotonic()
        sb = modal.Sandbox.create("python", "-u", "/pilot/worker.py", app=app, image=image, name=name,
                                  gpu="L40S", cpu=2, memory=4096, timeout=180, block_network=True,
                                  env={"NVIDIA_DRIVER_CAPABILITIES":"all"})
        record["sandbox_id"] = sb.object_id
        save()
        try:
            for line in sb.stdout:
                if line.startswith("RESULT "):
                    record["result"] = json.loads(line[7:])
                    save()
            sb.wait(raise_on_termination=False)
            record["exit_code"] = sb.returncode
            record["stderr"] = sb.stderr.read()[-1500:]
        finally:
            sb.terminate()
            record["sandbox_create_through_cleanup_s"] = time.monotonic() - started
            save()
    if record.get("exit_code") != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
