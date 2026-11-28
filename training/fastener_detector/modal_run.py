"""Bounded offline training and reload in the pinned event image."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from time import monotonic
import uuid

import modal

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
VOLUME = "reality-check-flux3-pilot"
MODULE = "training.fastener_detector"
GPU = "RTX-PRO-6000"


def archive(output, dataset, splits):
    with tarfile.open(output,"w:gz") as tar:
        for split in splits:
            root = dataset/split
            manifest = json.loads((root/"manifest.json").read_text())
            for relative,digest in manifest["files"].items():
                if relative.endswith("-goal.jpg") or (split=="final" and
                    (relative=="truth.json" or relative.startswith("labels/"))):
                    continue
                source = root/relative
                if sha256(source.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Dataset digest changed: {source}")
                tar.add(source,arcname=str(Path(split)/relative))
            tar.add(root/"manifest.json",arcname=str(Path(split)/"manifest.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--epochs",type=int,default=28)
    parser.add_argument("--eval-run",help="Train run basename for a fresh final-only GPU reload")
    args = parser.parse_args()
    if args.eval_run and (not args.eval_run.startswith("fastener-fit-") or "/" in args.eval_run):
        parser.error("Expected the immutable training run basename")
    mode = "eval" if args.eval_run else "fit"
    run = f"fastener-{mode}-"+uuid.uuid4().hex[:12]
    args.output.mkdir(parents=True,exist_ok=False)
    volume = modal.Volume.from_name(VOLUME,environment_name="main")
    remote = f"/experiments/fastener-detector/{run}"
    source = Path(__file__).parent
    revision = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    with tempfile.TemporaryDirectory() as tmp:
        packet = Path(tmp)/"dataset.tgz"
        archive(packet,args.dataset,["final"] if args.eval_run else ["train","dev"])
        app = modal.App(run)
        image = (modal.Image.from_registry(IMAGE,
                 setup_dockerfile_commands=["USER root","ENTRYPOINT []","WORKDIR /repo"])
                 .add_local_dir(source,"/repo/training/fastener_detector",
                                ignore=["**/__pycache__","evidence/**","*.md"])
                 .add_local_file(packet,"/inputs/dataset.tgz"))
        if args.eval_run:
            weights = f"/artifacts/experiments/fastener-detector/{args.eval_run}/fastener_detector.safetensors"
            command = (f"python -u -m {MODULE}.predict /scratch/data/final "
                       f"{weights} /artifacts{remote}")
            outputs = ["predictions.json","runtime.json"]
        else:
            command = f"python -u -m {MODULE}.fit /scratch/data /artifacts{remote} --epochs {args.epochs}"
            outputs = ["fastener_detector.safetensors","training.json"]
        with modal.enable_output(), app.run(environment_name="main"):
            started = monotonic()
            box = modal.Sandbox.create("sh","-ec",f"mkdir -p /scratch/data /scratch/xdg/torch/kernels; "
                f"tar -xzf /inputs/dataset.tgz -C /scratch/data; cd /repo; exec {command}",
                app=app,image=image,name=run,gpu=GPU,cpu=4,memory=12288,timeout=900,
                block_network=True,volumes={"/artifacts":volume})
            record = dict(app_id=app.app_id,sandbox_id=box.object_id,run=run,code_revision=revision,
                          runtime=IMAGE,network_blocked=True,gpu=GPU,data_sha256=sha256(packet.read_bytes()).hexdigest(),
                          remote=remote,mode=mode,fit_run=args.eval_run)
            path = args.output/"launch.json"
            path.write_text(json.dumps(record,indent=2)+"\n")
            try:
                with (args.output/"stdout.log").open("x") as log:
                    for line in box.stdout:
                        print(line,end="",flush=True)
                        log.write(line)
                        log.flush()
                box.wait(raise_on_termination=False)
                errors = box.stderr.read()
                (args.output/"stderr.log").write_text(errors)
                record.update(exit_code=box.returncode,elapsed_s=monotonic()-started)
                path.write_text(json.dumps(record,indent=2)+"\n")
                if box.returncode:
                    raise SystemExit(errors)
                for name in outputs:
                    (args.output/name).write_bytes(b"".join(volume.read_file(remote+"/"+name)))
            finally:
                box.terminate()


if __name__ == "__main__":
    main()
