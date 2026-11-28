"""Run one team GPU sandbox in the exact v13 image and block the network."""

import argparse
import json
from pathlib import Path
from time import monotonic
import uuid

import modal

from .constants import POLICY_IMAGE, VOLUME


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("packet_dir", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--splits", nargs="+")
    args = parser.parse_args()
    source = Path(__file__).parent
    run_id = "rc-moondream-" + uuid.uuid4().hex[:12]
    app = modal.App(run_id)
    image = (modal.Image.from_registry(POLICY_IMAGE,
                 setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
             .add_local_file(source / "infer.py", "/probe/infer.py")
             .add_local_file(source / "constants.py", "/probe/constants.py"))
    names = args.splits or ["probe"]
    packets = []
    for name in names:
        root = args.packet_dir / name if args.splits else args.packet_dir
        destination = f"/inputs/{name}"
        packets.append(destination + "/packet.json")
        image = image.add_local_file(root / "packet.json", packets[-1])
        if args.splits:
            image = image.add_local_dir(root / "rgb", destination + "/rgb")
        else:
            for frame in {row["image"] for row in json.loads((root / "packet.json").read_text())}:
                image = image.add_local_file(root / frame, destination + "/" + frame)
    volume = modal.Volume.from_name(VOLUME, environment_name="main").read_only()
    with args.log.open("x") as log, modal.enable_output(), app.run(environment_name="main"):
        started = monotonic()
        box = modal.Sandbox.create(
            "python", "-u", "/probe/infer.py", *packets,
            app=app, image=image, gpu="RTX-PRO-6000", cpu=2, memory=8192, timeout=900,
            name=run_id, block_network=True, volumes={"/weights": volume},
        )
        try:
            recorded = dict(app=app.app_id, sandbox=box.object_id, run=run_id, image=POLICY_IMAGE)
            log.write("LAUNCH " + json.dumps(recorded) + "\n")
            for line in box.stdout:
                if not line.startswith("INFERRED ") or not args.splits:
                    print(line, end="", flush=True)
                log.write(line)
                log.flush()
            box.wait(raise_on_termination=False)
            log.write("EXIT " + json.dumps(dict(code=box.returncode, elapsed_s=monotonic()-started))+"\n")
            if box.returncode:
                error = box.stderr.read()
                log.write(error)
                raise SystemExit(error)
        finally:
            box.terminate()


if __name__ == "__main__":
    main()
