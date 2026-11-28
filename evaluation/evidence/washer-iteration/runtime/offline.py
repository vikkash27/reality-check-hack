"""CPU-only exact-image qualification of the frozen root, with no network inside the sandbox."""
import argparse
import json
from pathlib import Path
from time import monotonic
import uuid
import modal

IMAGE="ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
COMMAND = """set -eu
mkdir -p /scratch
chmod 1777 /scratch
chmod -R a+rX /submission /weights
cd /submission
exec setpriv --reuid=10001 --regid=10001 --clear-groups sh -ec '
python -c "import platform,os; print(platform.machine(), platform.python_version(), os.geteuid(), flush=True)"
exec python -u scripts/selftest.py --weights /weights'
"""

def main(export, output):
    output.mkdir(exist_ok=False,parents=True)
    app=modal.App("washer-frozen-root-"+uuid.uuid4().hex[:8])
    image=(modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
        .add_local_dir(export/"source","/submission").add_local_dir(export/"weights","/weights"))
    with modal.enable_output(),app.run(environment_name="main"):
        start=monotonic()
        box=modal.Sandbox.create("sh","-ec",COMMAND,app=app,image=image,cpu=2,memory=4096,timeout=300,
            block_network=True,env=dict(PYTHONDONTWRITEBYTECODE="1",RC_WEIGHTS_DIR="/weights",HOME="/scratch",
            TMPDIR="/scratch",XDG_CACHE_HOME="/scratch",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
        rec=dict(app=app.app_id,sandbox=box.object_id,image=IMAGE,network_blocked=True,cpu=2,ram_mib=4096,gpu=0)
        def save():
            (output/"runtime.json").write_text(json.dumps(rec,indent=2)+"\n")
        save()
        try:
            with (output/"selftest.log").open("w") as log:
                for line in box.stdout:
                    log.write(line);log.flush();print(line,end="",flush=True)
            box.wait(raise_on_termination=False)
            (output/"stderr.log").write_text(box.stderr.read())
            rec.update(exit_code=box.returncode,elapsed_s=monotonic()-start);save()
            if box.returncode:
                raise SystemExit(box.returncode)
        finally:
            box.terminate()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("export",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();main(args.export,args.output)
