"""Verify actual learned checkpoint in the pinned network-blocked organiser image."""
import argparse
import json
from pathlib import Path
from time import monotonic
import uuid
import modal

IMAGE="ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("export",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    app=modal.App("learned-joint-verify-"+uuid.uuid4().hex[:10])
    image=(modal.Image.from_registry(IMAGE,setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
           .add_local_dir(args.export/"source","/submission")
           .add_local_dir(args.export/"weights","/weights"))
    with modal.enable_output(),app.run(environment_name="main"):
        started=monotonic()
        box=modal.Sandbox.create("sh","-ec","cd /submission; exec python -u scripts/selftest.py --weights /weights",
            app=app,image=image,cpu=2,memory=4096,timeout=300,block_network=True,
            env={"OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1","RC_WEIGHTS_DIR":"/weights"})
        record=dict(app=app.app_id,sandbox=box.object_id,image=IMAGE,network_blocked=True)
        try:
            with (args.output/"selftest.log").open("x") as log:
                for line in box.stdout:
                    print(line,end="",flush=True)
                    log.write(line)
            box.wait(raise_on_termination=False)
            error=box.stderr.read()
            (args.output/"stderr.log").write_text(error)
            record.update(exit_code=box.returncode,elapsed_s=monotonic()-started)
            (args.output/"runtime.json").write_text(json.dumps(record,indent=2)+"\n")
            if box.returncode:raise SystemExit(error)
        finally:box.terminate()


if __name__=="__main__":main()
