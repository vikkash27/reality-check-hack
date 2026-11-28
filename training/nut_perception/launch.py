"""One offline GPU extraction. Queue time is recorded separately from GPU allocation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid

import modal

VOLUME = "reality-check-flux3-pilot"
BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def launch(data, source, artifacts):
    artifacts.mkdir(exist_ok=False, parents=True)
    receipt = artifacts / "launch.json"
    name = "nut-perception-" + uuid.uuid4().hex[:12]
    record = dict(run=name, revision=subprocess.check_output(["git", "rev-parse", "HEAD"],
                  cwd=ROOT, text=True).strip(), volume=VOLUME, gpu="RTX-PRO-6000",
                  base=BASE, image=IMAGE, sandbox_timeout=330, maximum_gpu_seconds=420)
    vol = modal.Volume.from_name(VOLUME, environment_name="main")
    pins = json.loads((ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json").read_text())
    for rel, expected in pins.items():
        if rel.startswith("flux_action/"):
            assert hashlib.sha256((source / rel).read_bytes()).hexdigest() == expected
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        jpg = tmp / "rgb"
        jpg.mkdir()
        for split in ("train", "val", "test"):
            rows = json.loads((data / (split + ".json")).read_text())["rows"]
            for row in rows:
                for field in ("images", "goal"):
                    key = row[field]["right"] + ".jpg"
                    shutil.copyfile(data / "jpeg" / key, jpg / key)
        with tarfile.open(artifacts / "dataset.tar", "w") as tar:
            tar.add(data, arcname="dataset")
        record["dataset_sha256"] = hashlib.sha256((artifacts / "dataset.tar").read_bytes()).hexdigest()
        record["frames"] = len(list(jpg.iterdir()))
        receipt.write_text(json.dumps(record, indent=2))
        remote = "runs/" + name
        with vol.batch_upload() as upload:
            upload.put_file(artifacts / "dataset.tar", remote + "/dataset.tar")
        image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        image = image.add_local_dir(source / "flux_action", "/team/flux_action", ignore=["**/__pycache__/**"])
        image = image.add_local_file(HERE / "native.py", "/team/native.py").add_local_dir(jpg, "/rgb")
        with modal.App(name).run(environment_name="main") as app:
            image.build(app)
            output = "/flux/" + remote + "/maps"
            sandbox = modal.Sandbox.create("/opt/venv/bin/python", "-u", "/team/native.py",
                "/flux/models/" + BASE, "/rgb", output, app=app, image=image,
                gpu="RTX-PRO-6000", timeout=330, memory=32768, cpu=2, name=name,
                block_network=True, volumes={"/flux": vol}, env={"PYTHONPATH": "/team",
                "F3_NATTEN_BACKEND": "flex-fna", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"})
            start = time.monotonic()
            record.update(app=app.app_id, sandbox=sandbox.object_id, image_id=image.object_id)
            receipt.write_text(json.dumps(record, indent=2))
            print(name, sandbox.object_id, flush=True)
            try:
                sandbox.wait(raise_on_termination=False)
                record["exit"] = sandbox.returncode
                for filename, stream in (("stdout", sandbox.stdout), ("stderr", sandbox.stderr)):
                    (artifacts / (filename + ".log")).write_text(stream.read())
            finally:
                sandbox.terminate()
                record["client_wall_s"] = time.monotonic() - start
                receipt.write_text(json.dumps(record, indent=2))
    if record["exit"]:
        raise RuntimeError("GPU extraction failed, see stderr.log")
    maps = artifacts / "maps"
    maps.mkdir()
    for entry in vol.listdir(remote + "/maps"):
        (maps / Path(entry.path).name).write_bytes(b"".join(vol.read_file(entry.path)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("data", "source", "artifacts"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    launch(args.data, args.source, args.artifacts)
