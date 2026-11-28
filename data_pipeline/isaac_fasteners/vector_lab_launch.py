"""Run the frozen vector articulation probe on one bounded Modal sandbox."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile

import modal
from data_pipeline.isaac_fasteners.contact_lab import IMAGE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gpu",choices=("L40S","L4"),default="L40S")
    p.add_argument("--cap-seconds",type=int,default=600,choices=range(90,601),metavar="90..600")
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    bundle = io.BytesIO()
    with ZipFile(bundle,"w",ZIP_DEFLATED) as z:
        for name,expected in json.loads((a.pack/"manifest.json").read_text()).items():
            value = (a.pack/name).read_bytes()
            if Path(name).name != name or hashlib.sha256(value).hexdigest() != expected:
                raise ValueError(f"Input mismatch {name}")
            z.writestr(name,value)
    worker = Path(__file__).with_name("vector_lab_worker.py")
    app = modal.App("rc-vector-grasp-"+a.out.name)
    image = modal.Image.from_registry(IMAGE, add_python="3.12", setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
    with modal.enable_output(), app.run(environment_name="main"):
        record = dict(app_id=app.app_id, image=IMAGE, envs=3, gpu=a.gpu, timeout_s=a.cap_seconds, cpu_cores=6,
                      memory_mib=32768,input_manifest_sha256=hashlib.sha256((a.pack/"manifest.json").read_bytes()).hexdigest(),
                      attempts=[])
        def save():
            (a.out/"run.json").write_text(json.dumps(record,indent=2)+"\n")
        save()
        sb = modal.Sandbox.create("sleep",str(a.cap_seconds),app=app,image=image,gpu=a.gpu,cpu=6,memory=32768,timeout=a.cap_seconds,
            env={"ACCEPT_EULA":"Y","OMNI_KIT_ACCEPT_EULA":"YES","NVIDIA_DRIVER_CAPABILITIES":"all",
                 "VK_ICD_FILENAMES":"/tmp/icd.json","__EGL_VENDOR_LIBRARY_FILENAMES":"/tmp/egl.json"})
        record.update(sandbox_id=sb.object_id,modal_image=image.object_id)
        save()
        try:
            fs = sb.filesystem
            fs.write_bytes(bundle.getvalue(),"/tmp/vector.zip")
            fs.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}',"/tmp/icd.json")
            fs.write_bytes(b'{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}',"/tmp/egl.json")
            prep = sb.exec("bash","-ec","chmod 644 /tmp/icd.json /tmp/egl.json; mkdir /tmp/rc-vector; python -m zipfile -e /tmp/vector.zip /tmp/rc-vector; chown -R isaaclab /tmp/rc-vector")
            prep.wait()
            if prep.returncode:
                raise RuntimeError(prep.stderr.read())
            for i in range(3):
                code = worker.read_bytes()
                sha = hashlib.sha256(code).hexdigest()
                fs.write_bytes(code,"/tmp/rc-vector/worker.py")
                attempt = dict(worker_sha256=sha,events=[])
                record["attempts"].append(attempt)
                cmd = "chmod 644 /tmp/rc-vector/worker.py; exec runuser -u isaaclab -- bash -c 'cd /workspace/isaaclab; exec ./isaaclab.sh -p /tmp/rc-vector/worker.py --visualizer none --device cpu' 2>&1"
                proc = sb.exec("bash","-c",cmd,timeout=min(520,a.cap_seconds-10))
                pending = ""
                with (a.out/f"kit-{i}.log").open("x") as f:
                    for block in proc.stdout:
                        f.write(block)
                        f.flush()
                        pending += block
                        while "\n" in pending:
                            line,pending = pending.split("\n",1)
                            if line.startswith("VECTOR "):
                                item = json.loads(line[7:])
                                attempt["events"].append(item)
                                print(item,flush=True)
                                save()
                proc.wait()
                attempt["exit_code"] = proc.returncode
                save()
                if any(e["event"]=="complete" for e in attempt["events"]):
                    (a.out/"result.json").write_bytes(fs.read_bytes("/tmp/rc-vector/result.json"))
                    return
                # One already-running sandbox can accept a corrected worker within its original cap.
                deadline = time.monotonic()+75
                while time.monotonic() < deadline and hashlib.sha256(worker.read_bytes()).hexdigest()==sha:
                    time.sleep(2)
                if hashlib.sha256(worker.read_bytes()).hexdigest()==sha:
                    raise RuntimeError("Worker did not complete")
        finally:
            sb.terminate()
            save()


if __name__ == "__main__":
    main()
