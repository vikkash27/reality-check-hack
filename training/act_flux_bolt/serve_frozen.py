"""Start a detached eval bridge from the already verified participant and weights."""

import argparse
import base64
import hashlib
import http.client
import io
import json
import secrets
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import modal

from .launch import IMAGE

HERE = Path(__file__).resolve().parent


def private_json(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
        json.dump(data, temp)
    Path(temp.name).replace(path)


def warm(info):
    target = urlsplit(info["url"])
    c = http.client.HTTPSConnection(target.hostname, target.port or 443, timeout=120)
    packet = {
        "images": {
            r: base64.b64encode(
                (HERE.parents[1] / "scripts/sample_obs" / (r + ".jpg")).read_bytes()
            ).decode()
            for r in ("wrist", "left", "right")
        },
        "proprio": {"joint_pos": [0, -1.57, 1.57, -1.57, -1.57, 0], "gripper": 1.0},
    }
    reference = json.loads((HERE / "evidence/bridge-smoke.json").read_bytes())
    results = []
    for old in reference["calls"]:
        variant = old["variant"]
        started = time.monotonic()
        c.request(
            "POST",
            "/act",
            json.dumps({**packet, "variant": variant}),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + info["token"],
            },
        )
        r = c.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"GPU bridge returned {r.status}")
        result = json.loads(data)
        rows = [
            v for a in result["action"]["actions"] for v in [*a["values"], a["gripper"]]
        ]
        if rows != old["rows"] or result["model_sha256"] != info["model_sha256"]:
            raise ValueError("Recovered participant differs from recorded commands")
        results.append(
            {
                "variant": variant,
                "elapsed_s": time.monotonic() - started,
                "inference_s": result["inference_s"],
            }
        )
    c.close()
    return results


def launch(dest):
    dest.mkdir(mode=0o700, exist_ok=True, parents=True)
    pending = dest / "bridge-pending.json"
    if pending.exists():
        info = json.loads(pending.read_bytes())
        sb = modal.Sandbox.from_id(info["sandbox"])
        if sb.poll() is not None:
            raise RuntimeError("Existing lease ended. Archive its receipt first.")
    else:
        artifact = json.loads((HERE / "evidence/winner.json").read_bytes())
        vol = modal.Volume.from_name(artifact["volume"], environment_name="main")
        source = b"".join(vol.read_file(artifact["source_zip"]))
        if hashlib.sha256(source).hexdigest() != artifact["source_zip_sha256"]:
            raise ValueError("Participant archive differs")
        (dest / "participant.zip").write_bytes(source)
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(io.BytesIO(source)) as archive:
                archive.extractall(tmp)
            shutil.copyfile(
                HERE / "serve.py", Path(tmp) / "training/act_flux_bolt/serve.py"
            )
            image = modal.Image.from_registry(
                IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
            ).add_local_dir(tmp, "/team")
            app = modal.App.lookup(
                "dex12-act-flux-frozen-bridge",
                environment_name="main",
                create_if_missing=True,
            )
            token = secrets.token_urlsafe(32)
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "-m",
                "training.act_flux_bolt.serve",
                name="dex12-act-flux-step08000",
                app=app,
                image=image,
                workdir="/team",
                gpu="RTX-PRO-6000",
                cpu=2,
                memory=32768,
                timeout=10800,
                volumes={"/volume": vol.read_only()},
                encrypted_ports=[8080],
                outbound_cidr_allowlist=[],
                env={
                    "BRIDGE_TOKEN": token,
                    "PYTHONPATH": "/team",
                    "F3_NATTEN_BACKEND": "flex-fna",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "OMP_NUM_THREADS": "2",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            info = {
                "sandbox": sb.object_id,
                "token": token,
                "model_sha256": artifact["act_sha256"],
                "app": app.app_id,
            }
            private_json(pending, info)
            print("Started", sb.object_id, flush=True)
    for line in sb.stdout:
        if line.strip() == "READY " + info["model_sha256"]:
            break
    else:
        raise RuntimeError("Bridge exited without readiness")
    info["url"] = sb.tunnels()[8080].url
    results = warm(info)
    private_json(dest / "bridge.json", info)
    (dest / "recovery.json").write_text(
        json.dumps(
            {
                "sandbox": sb.object_id,
                "app": info["app"],
                "sha": info["model_sha256"],
                "calls": results,
            },
            indent=2,
        )
        + "\n"
    )
    print("READY", dest / "bridge.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("private_dir", type=Path)
    launch(parser.parse_args().private_dir)
