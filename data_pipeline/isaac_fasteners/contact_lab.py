"""Preflight NVIDIA's pinned Lab container or run its bounded contact worker."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import signal
import uuid
from zipfile import ZipFile

import modal

IMAGE = "nvcr.io/nvidia/isaac-lab@sha256:88f1d5c1b588299897eeddc5c7f6376d11d1bfb8224896ae288ea13bf6e8f1e2"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("preflight", "run"))
    cli.add_argument("--pack", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    app = modal.App("rc-contact-lab-"+uuid.uuid4().hex[:10])
    image = modal.Image.from_registry(IMAGE, add_python="3.12", setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
    receipt = dict(image=IMAGE, mode=args.mode)

    def save():
        (args.out/"run.json").write_text(json.dumps(receipt,indent=2)+"\n")

    def timeout(*args):
        raise TimeoutError("Lab image CPU build exceeded 480 seconds")

    with modal.enable_output(), app.run(environment_name="main"):
        receipt["app_id"] = app.app_id
        save()
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(480)
        try:
            image.build(app)
        finally:
            signal.alarm(0)
        receipt["modal_image"] = image.object_id
        save()
        if args.mode == "preflight":
            sb = modal.Sandbox.create("sleep", "90", app=app, image=image, cpu=2, memory=4096, timeout=90)
            receipt["sandbox_id"] = sb.object_id
            save()
            try:
                code = "import sys,json,importlib.util,importlib.metadata as m; print(json.dumps({'python':sys.version,'lab_spec':str(importlib.util.find_spec('isaaclab')),'isaacsim_spec':str(importlib.util.find_spec('isaacsim')),'packages':{n:next((d.version for d in m.distributions() if d.metadata.get('Name','').lower()==n),None) for n in ['isaaclab','isaaclab-physx','torch','warp-lang','numpy']}}))"
                proc = sb.exec("bash", "-c", 'cd /workspace/isaaclab; exec ./isaaclab.sh -p -c "$1"',
                               "contact-preflight", code, timeout=60)
                text = proc.stdout.read()
                proc.wait()
                receipt.update(exit_code=proc.returncode, stdout=text, stderr=proc.stderr.read())
                if proc.returncode == 0:
                    lines = [line for line in text.splitlines() if line.startswith("{")]
                    receipt["activation_ok"] = json.loads(lines[-1])["isaacsim_spec"] != "None"
                print(text, flush=True)
            finally:
                sb.terminate()
                save()
            if receipt["exit_code"] or not receipt.get("activation_ok"):
                raise SystemExit(1)
            return

        if args.pack is None:
            cli.error("run requires --pack")
        payload = io.BytesIO()
        receipt["input_manifest_sha256"] = hashlib.sha256((args.pack/"manifest.json").read_bytes()).hexdigest()
        receipt["workers_sha256"] = {}
        with ZipFile(payload, "w") as archive:
            for name, expected in json.loads((args.pack/"manifest.json").read_text()).items():
                data = (args.pack/name).read_bytes()
                if Path(name).name != name or hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Changed contact package")
                archive.writestr(name, data)
            for name in ("contact_worker.py", "contact_lab_worker.py"):
                data = Path(__file__).with_name(name).read_bytes()
                receipt["workers_sha256"][name] = hashlib.sha256(data).hexdigest()
                archive.writestr(name, data)
        sb = modal.Sandbox.create("sleep", "600", app=app, image=image, gpu="L40S",cpu=6,memory=32768,timeout=600,
                env={"ACCEPT_EULA":"Y","OMNI_KIT_ACCEPT_EULA":"YES","NVIDIA_DRIVER_CAPABILITIES":"all",
                     "VK_ICD_FILENAMES":"/tmp/icd.json","__EGL_VENDOR_LIBRARY_FILENAMES":"/tmp/egl.json"})
        receipt.update(sandbox_id=sb.object_id, gpu="L40S", timeout_s=600,
                       cpu=6, memory_mib=32768, events=[])
        save()
        try:
            sb.filesystem.write_bytes(payload.getvalue(),"/tmp/contact.zip")
            sb.filesystem.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}',"/tmp/icd.json")
            sb.filesystem.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}',"/tmp/egl.json")
            command = "set -eu; chmod 644 /tmp/icd.json /tmp/egl.json; mkdir /tmp/rc-contact; python -m zipfile -e /tmp/contact.zip /tmp/rc-contact; chown -R isaaclab /tmp/rc-contact; exec runuser -u isaaclab -- bash -c 'cd /workspace/isaaclab; exec ./isaaclab.sh -p /tmp/rc-contact/contact_lab_worker.py --visualizer none --device cpu' 2>&1"
            proc = sb.exec("bash","-c",command,timeout=590)
            with (args.out/"kit.log").open("w") as log:
                pending = ""
                for text in proc.stdout:
                    log.write(text)
                    log.flush()
                    pending += text
                    while "\n" in pending:
                        line, pending = pending.split("\n", 1)
                        if line.startswith("CONTACT "):
                            event = json.loads(line[8:])
                            receipt["events"].append(event)
                            print(event,flush=True)
                            save()
            proc.wait()
            receipt["exit_code"] = proc.returncode
            if any(e["event"]=="complete" for e in receipt["events"]):
                (args.out/"physx.json").write_bytes(sb.filesystem.read_bytes("/tmp/rc-contact/physx.json"))
        finally:
            sb.terminate()
            save()
        if not (args.out/"physx.json").exists():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
