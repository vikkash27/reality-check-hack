"""Single capped offline RTX allocation, with complete mounted inputs and a usage receipt."""

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VOLUME = "reality-check-flux3-pilot"
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"


async def usage(sb):
    from modal.client import _Client
    from modal_proto import api_pb2

    client = await _Client.from_env()
    m = await client.stub.SandboxGetResourceUsage(
        api_pb2.SandboxGetResourceUsageRequest(sandbox_id=sb)
    )
    gpu, cpu, ram = (
        m.gpu_nanosecs / 1e9,
        m.cpu_core_nanosecs / 1e9,
        m.mem_gib_nanosecs / 1e9,
    )
    return {
        "gpu_s": gpu,
        "cpu_core_s": cpu,
        "memory_gib_s": ram,
        "list_price_usd": gpu * 0.000842 + cpu * 0.00003942 + ram * 0.00000667,
    }


def launch(assets, fit, dest):
    dest.mkdir(exist_ok=False, parents=True)
    run = "smolvla-100-" + uuid4().hex[:12]
    remote = "runs/smolvla-comparison/" + run
    mount = "/volume/" + remote
    vol = modal.Volume.from_name(VOLUME, environment_name="main")
    with vol.batch_upload() as b:
        for name in ("base", "vlm"):
            b.put_directory(assets / name, remote + "/" + name)
        b.put_file(fit / "native-100.tar", remote + "/native-100.tar")
        b.put_file(fit / "fit-100/fit.json", remote + "/fit.json")
    print("inputs staged", remote, flush=True)
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        folder = stage / "smol_ur"
        folder.mkdir()
        for name in ("model.py", "fit.py", "participant.py"):
            shutil.copyfile(HERE / name, folder / name)
        (folder / "__init__.py").touch()
        shutil.copytree(ROOT / "scripts/sample_obs", stage / "scripts/sample_obs")
        for name in ("selftest.py", "make_example_weights.py"):
            shutil.copyfile(ROOT / "scripts" / name, stage / "scripts" / name)
        (stage / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "contract": "v0",
                    "entry_point": "smol_ur.participant:Participant",
                }
            )
        )
        img = modal.Image.from_registry(
            IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
        ).add_local_dir(stage, "/team")
        with modal.App(run).run(environment_name="main") as app:
            img.build(app)
            # One hard lifetime, no retry; GPU and CPU capacity plus RAM at list rates < $1.22.
            cmd = f"/opt/venv/bin/python -u /team/smol_ur/fit.py {mount} {mount}/native-100.tar {mount}/fit.json {mount}/adapted && /opt/venv/bin/python -u /team/scripts/selftest.py --weights {mount}"
            sb = modal.Sandbox.create(
                "bash",
                "-ec",
                cmd,
                image=img,
                app=app,
                gpu="RTX-PRO-6000",
                cpu=(2, 4),
                memory=(16384, 32768),
                timeout=1000,
                block_network=True,
                volumes={"/volume": vol},
                env={
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "2",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            record = {
                "run": run,
                "remote": remote,
                "volume": VOLUME,
                "sandbox": sb.object_id,
                "app": app.app_id,
                "image": IMAGE,
                "image_id": img.object_id,
                "cap_s": 1000,
                "cpu_max": 4,
                "memory_max_mib": 32768,
                "code": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
            }
            log = dest / "launch.json"
            log.write_text(json.dumps(record, indent=2))
            start = time.monotonic()
            try:
                sb.wait(raise_on_termination=False)
                record["exit"] = sb.returncode
                for name in ("stdout", "stderr"):
                    (dest / (name + ".log")).write_text(getattr(sb, name).read())
            finally:
                sb.terminate()
                record["client_s"] = time.monotonic() - start
                log.write_text(json.dumps(record, indent=2))
    for name in ("export.json", "projection.safetensors"):
        (dest / name).write_bytes(b"".join(vol.read_file(remote + "/adapted/" + name)))
    # The synchronous Modal client owns its own event loop. Fetch the meter
    # in a fresh process after the sandbox has stopped and the export is safe.
    subprocess.run(
        [sys.executable, __file__, "--meter", str(dest)], check=True, timeout=60
    )
    if record["exit"] or not (dest / "stdout.log").read_text().strip().endswith(
        "ALL PASS"
    ):
        raise RuntimeError("inspect retained logs")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--meter":
        dest = Path(sys.argv[2])
        record = json.loads((dest / "launch.json").read_bytes())
        meter = asyncio.run(asyncio.wait_for(usage(record["sandbox"]), timeout=45))
        (dest / "usage.json").write_text(json.dumps(meter, indent=2))
        sys.exit(0)
    p = argparse.ArgumentParser()
    for k in ("assets", "fit", "dest"):
        p.add_argument(k, type=Path)
    launch(**vars(p.parse_args()))
