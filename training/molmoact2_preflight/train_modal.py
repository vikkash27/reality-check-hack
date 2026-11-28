"""Request B200 immediately, fall back to H200 after a bounded queue."""

import argparse
import json
from pathlib import Path
import time
import uuid

import modal
from .constants import IMAGE, MODEL_SHA, VOLUME

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--updates", type=int, default=96)
parser.add_argument("--init-run")
args = parser.parse_args()
source = Path(__file__).parent
run = "molmoact2-fit-" + uuid.uuid4().hex[:12]
remote = "runs/" + run
app = modal.App(run)
image = (
    modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
    )
    .add_local_file(source / "train_expert.py", "/probe/train_expert.py")
    .add_local_file(source / "constants.py", "/probe/constants.py")
    .add_local_dir(args.data, "/inputs/data")
)
weights = modal.Volume.from_name(VOLUME, environment_name="main").read_only()
outputs = modal.Volume.from_name(
    "reality-check-vla-candidates", environment_name="main", create_if_missing=True
)
args.out.mkdir(parents=True, exist_ok=False)
record = dict(
    run=run,
    model=MODEL_SHA,
    image=IMAGE,
    request_order=["B200", "H200"],
    queue_limit_s=120,
    output_volume="reality-check-vla-candidates",
    remote=remote,
    network_blocked=True,
)
with modal.enable_output(), app.run(environment_name="main"):
    record["app"] = app.app_id
    (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
    box = None
    try:
        requests = []
        for device in ("B200", "H200"):
            queued = time.monotonic()
            box = modal.Sandbox.create(
                "sleep",
                "1200",
                app=app,
                image=image,
                name=run + "-" + device.lower(),
                gpu=device,
                cpu=8,
                memory=65536,
                timeout=1200,
                block_network=True,
                env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                volumes={"/weights": weights, "/artifacts": outputs},
            )
            receipt = dict(
                requested=device,
                sandbox=box.object_id,
                created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            requests.append(receipt)
            record["requests"] = requests
            (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
            print("REQUESTED", json.dumps(receipt), flush=True)
            while True:
                try:
                    receipt["task"] = box._resolve_task_id_for_logs()
                    receipt["queue_s"] = time.monotonic() - queued
                    break
                except Exception:
                    if device == "B200" and time.monotonic() - queued > 120:
                        box.terminate()
                        receipt["fallback_reason"] = "No assigned task after 120s"
                        box = None
                        break
                    time.sleep(5)
            if box is not None:
                break
        if box is None:
            raise RuntimeError("No GPU assignment")
        record["assigned_request"] = device
        (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        continuation = (
            [
                "--init-expert",
                "/artifacts/runs/" + args.init_run + "/action-expert.safetensors",
            ]
            if args.init_run
            else []
        )
        process = box.exec(
            "python",
            "-u",
            "/probe/train_expert.py",
            "/inputs/data",
            "/artifacts/" + remote,
            "--updates",
            str(args.updates),
            *continuation,
            timeout=900,
        )
        with (args.out / "stdout.log").open("w") as file:
            for line in process.stdout:
                print(line, end="", flush=True)
                file.write(line)
                file.flush()
        code = process.wait()
        (args.out / "stderr.log").write_text(process.stderr.read())
        record["code"] = code
        (args.out / "launch.json").write_text(json.dumps(record, indent=2) + "\n")
        for name in ("training.json",):
            (args.out / name).write_bytes(
                b"".join(outputs.read_file(remote + "/" + name))
            )
        if code:
            raise SystemExit((args.out / "stderr.log").read_text())
    finally:
        if box is not None:
            box.terminate()
