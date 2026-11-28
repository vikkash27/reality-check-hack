"""One bounded, network-isolated RTX check of the full pretrained FLUX action transformer."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import modal

from infra.modal.stage_flux import REVISION, VOLUME
from training.modal_pilot import PINNED_POLICY_IMAGE

ROOT = Path(__file__).resolve().parents[2]


async def meter(sid):
    from modal.client import _Client
    from modal_proto import api_pb2

    client = await _Client.from_env()
    value = await client.stub.SandboxGetResourceUsage(
        api_pb2.SandboxGetResourceUsageRequest(sandbox_id=sid)
    )
    return dict(
        gpu=value.gpu_type,
        gpu_s=value.gpu_nanosecs / 1e9,
        cpu_core_s=value.cpu_core_nanosecs / 1e9,
        memory_gib_s=value.mem_gib_nanosecs / 1e9,
    )


def launch(panel, native, dest):
    # A unique local directory prevents accidentally repeating the single allocation.
    dest.mkdir(exist_ok=False)
    name = "scale-public-native-" + uuid.uuid4().hex[:12]
    vol = modal.Volume.from_name(VOLUME, environment_name="main")
    remote = "runs/" + name
    record = dict(
        run=name,
        image=PINNED_POLICY_IMAGE,
        volume=VOLUME,
        remote=remote,
        timeout=315,
        base=REVISION,
        input_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(),
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for folder in ("training", "policy", "data_pipeline", "scripts", "examples"):
            # Include source plus the organiser's real sample JPEGs, no result bundles.
            for f in (ROOT / folder).rglob("*"):
                if f.is_file() and (
                    f.suffix == ".py"
                    or f.parent.name == "sample_obs"
                    or (folder == "examples" and f.name == "manifest.json")
                ):
                    target = root / f.relative_to(ROOT)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
        pins = json.loads(
            (
                ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json"
            ).read_bytes()
        )
        for rel, sha in pins.items():
            if rel.startswith("flux_action/"):
                f = native / rel
                if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
                    raise ValueError("native source mismatch " + rel)
                (root / rel).parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(f, root / rel)
        (root / "manifest.json").write_text(
            json.dumps(
                dict(
                    schema_version=3,
                    contract="v0",
                    entry_point="training.transfer_fit_policy:TransferPolicy",
                )
            )
        )
        image = modal.Image.from_registry(
            PINNED_POLICY_IMAGE,
            setup_dockerfile_commands=["USER root", "ENTRYPOINT []"],
        )
        image = (
            image.run_commands("mkdir -p /scratch/tmp /scratch/home")
            .add_local_dir(root, "/team")
            .add_local_file(panel, "/inputs/panel.tar")
        )
        with modal.App(name).run(environment_name="main") as app:
            image.build(app)
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "-m",
                "training.transfer_fit",
                "--weights",
                "/flux/models/" + REVISION,
                "--legacy",
                "/inputs/panel.tar",
                "--steps",
                "160",
                "--output",
                "/flux/" + remote,
                app=app,
                image=image,
                gpu="RTX-PRO-6000",
                cpu=4,
                memory=65536,
                timeout=315,
                block_network=True,
                volumes={"/flux": vol},
                env={
                    "PYTHONPATH": "/team",
                    "F3_NATTEN_BACKEND": "flex-fna",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "2",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            start = time.monotonic()
            record.update(
                app=app.app_id, sandbox=sb.object_id, image_id=image.object_id
            )
            (dest / "launch.json").write_text(json.dumps(record, indent=2))
            try:
                sb.wait(raise_on_termination=False)
                record["exit"] = sb.returncode
                for k in ("stdout", "stderr"):
                    (dest / (k + ".log")).write_text(getattr(sb, k).read())
            finally:
                sb.terminate()
                record["client_s"] = time.monotonic() - start
                (dest / "launch.json").write_text(json.dumps(record, indent=2))
    # Open a fresh client for the post-termination meter, outside the app's task context.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "training.scale_public_fit.meter",
            record["sandbox"],
            str(dest / "usage.json"),
        ],
        check=True,
    )
    for e in vol.listdir(remote, recursive=True):
        if e.path.endswith(".json"):
            target = dest / Path(e.path).relative_to(remote)
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(b"".join(vol.read_file(e.path)))
    if record["exit"] or not (dest / "stdout.log").read_text().rstrip().endswith(
        "ALL PASS"
    ):
        raise RuntimeError("native run incomplete; inspect persisted evidence")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "native", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    launch(a.panel, a.native, a.dest)
