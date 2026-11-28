"""Pass fresh local public observations to the trained native action model on one GPU."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import modal

from .native_launch import ROOT, VOLUME, PINNED_POLICY_IMAGE
from .stem import BASE


def launch(artifact, native, dest, sim_python, loader, seconds):
    import hashlib

    if not 60 <= seconds <= 500:
        raise ValueError("max bridge wall time is 500 seconds after ready")
    record = json.loads((artifact / "launch.json").read_bytes())
    if record.get("exit") != 0 or not (
        artifact / "stdout.log"
    ).read_text().strip().endswith("ALL PASS"):
        raise ValueError("need actual full native model gate")
    dest.mkdir(parents=True, exist_ok=False)
    name = "scale-native-local-" + uuid.uuid4().hex[:10]
    app = modal.App(name)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    adapter = "/flux/" + record["remote"] + "/legacy"
    pin = json.loads((artifact / "legacy/export.json").read_bytes())["sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        import shutil

        source = Path(tmp)
        pins = json.loads(
            (
                ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json"
            ).read_bytes()
        )
        for rel, digest in pins.items():
            if rel.startswith("flux_action/"):
                src = native / rel
                if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
                    raise ValueError(rel)
                (source / rel).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src, source / rel)
        (source / "data_pipeline").mkdir()
        for name in ("__init__.py", "command_labels.py"):
            shutil.copy2(ROOT / "data_pipeline" / name, source / "data_pipeline" / name)
        for folder in ("policy", "training"):
            shutil.copytree(
                ROOT / folder,
                source / folder,
                ignore=shutil.ignore_patterns("evidence", "__pycache__"),
            )
        image = modal.Image.from_registry(
            PINNED_POLICY_IMAGE,
            setup_dockerfile_commands=["USER root", "ENTRYPOINT []"],
        )
        image = image.add_local_dir(source, "/team")
        with app.run(environment_name="main"):
            image.build(app)
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "-m",
                "training.scale_public_fit.serve_native",
                "/flux/models/" + BASE,
                adapter,
                pin,
                app=app,
                image=image,
                gpu="RTX-PRO-6000",
                cpu=2,
                memory=61440,
                timeout=seconds,
                block_network=True,
                volumes={"/flux": volume},
                env={
                    "PYTHONPATH": "/team",
                    "F3_NATTEN_BACKEND": "flex-fna",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "2",
                },
            )

            def replies():
                buffer = ""
                for chunk in sb.stdout:
                    buffer += chunk
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        if line.startswith("REPLY "):
                            yield json.loads(line[6:])

            stream = replies()
            tic = time.monotonic()
            cap = dict(
                app=app.app_id,
                sandbox=sb.object_id,
                source_native_run=record["run"],
                adapter_sha256=pin,
                wall_cap_s=seconds,
                order=[25161016, 25161001, 25161000, 25161017],
                mix=0.2,
                env="Mac engine; private GPU inference",
            )
            (dest / "launch.json").write_text(json.dumps(cap, indent=2))
            if not next(stream, {}).get("ready"):
                (dest / "stderr.log").write_text(sb.stderr.read())
                raise RuntimeError("GPU bridge failed to load")
            cap["queue_and_load_s"] = time.monotonic() - tic
            started = time.monotonic()
            cap["calls"] = 0
            cap["inference_s"] = 0.0
            try:
                for seed in cap["order"]:
                    cmd = [
                        str(sim_python),
                        "-u",
                        "-m",
                        "evaluation.scale_public_fit.native_bridge",
                        str(seed),
                        str(dest),
                        str(loader),
                    ]
                    with (
                        (dest / f"{seed}.log").open("w") as log,
                        subprocess.Popen(
                            cmd,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=log,
                            text=True,
                        ) as proc,
                    ):
                        try:
                            for line in proc.stdout:
                                if not line.startswith('{"obs":'):
                                    log.write(line)
                                    continue
                                if time.monotonic() - started > seconds:
                                    raise TimeoutError("bridge wall budget")
                                packet = json.loads(line)["obs"]
                                sb.stdin.write(
                                    json.dumps(packet, separators=(",", ":")) + "\n"
                                )
                                sb.stdin.drain()
                                response = next(stream)
                                cap["calls"] += 1
                                cap["inference_s"] += response["inference_s"]
                                proc.stdin.write(json.dumps(response) + "\n")
                                proc.stdin.flush()
                        finally:
                            if (
                                proc.poll() is None
                                and not (dest / f"{seed}-flux.json").is_file()
                            ):
                                proc.kill()
                        if proc.wait():
                            raise RuntimeError(f"local case {seed} failed")
            finally:
                sb.terminate()
                cap["wall_after_ready_s"] = time.monotonic() - started
                (dest / "launch.json").write_text(json.dumps(cap, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("artifact", "native", "dest", "sim_python", "loader"):
        p.add_argument(k, type=Path)
    p.add_argument("--seconds", type=int, default=480)
    a = p.parse_args()
    launch(a.artifact, a.native, a.dest, a.sim_python, a.loader, a.seconds)
