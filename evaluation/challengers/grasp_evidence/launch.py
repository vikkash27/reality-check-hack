"""Run the frozen panel in a single time-capped, offline GPU sandbox."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import uuid

import modal

from infra.modal.fastener_phase import CLASSICAL, GPU, PACK, PINNED_POLICY_IMAGE, ROOT, VOLUME, make_image


HERE = Path(__file__).resolve().parent
CAP_SECONDS = 280


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    launch = json.loads((ROOT / "training/evidence/fastener-phase-ace7ebde2ec9/launch.json").read_text())
    sources = json.loads((ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json").read_text())
    assert (args.pack / "PUBLISHED_FROM").read_text().strip() == PACK
    assert digest(args.pack / "engine/uv.lock") == digest(args.cache / "pilot/engine/uv.lock")
    ref = "grasp-evidence-" + uuid.uuid4().hex[:12]
    out = args.output / ref
    out.mkdir(parents=True)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with tempfile.TemporaryDirectory() as tmp, modal.App("reality-check-grasp-evidence").run(environment_name="main") as app:
        tmp = Path(tmp)
        team = tmp / "team"
        for base, pins in [(ROOT, launch["team_sources"]), (args.cache / "source", sources)]:
            for name, expected in pins.items():
                if base != ROOT and not name.startswith("flux_action/"):
                    continue
                src = base / name
                if digest(src) != expected:
                    raise ValueError(f"Source mismatch: {name}")
                (team / name).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src, team / name)
        image = make_image(modal.Image.from_registry(PINNED_POLICY_IMAGE,
            setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]), args.cache).add_local_dir(team, "/team")
        for name, commit in [("rc88", CLASSICAL), ("kit", "7dc723c")]:
            tree = tmp / name
            tree.mkdir()
            archive = tmp / (name + ".tar")
            with archive.open("wb") as f:
                subprocess.run(["git", "archive", commit], cwd=ROOT, stdout=f, check=True)
            with tarfile.open(archive) as f:
                f.extractall(tree, filter="data")
            image = image.add_local_dir(tree, "/" + name)
        image = image.add_local_dir(args.pack / "engine", "/current/engine", ignore=["**/__pycache__/**", "**/*.pyc"])
        image = image.add_local_file(args.pack / "PUBLISHED_FROM", "/current/PUBLISHED_FROM")
        for name, expected in launch["calibration"].items():
            if digest(args.calibration / name) != expected:
                raise ValueError("Wrong geometry calibration")
            image = image.add_local_file(args.calibration / name, "/calibration/" + name)
        for name in ["native.py", "guard.py", "rollout.py", "protocol.json"]:
            image = image.add_local_file(HERE / name, "/grasp/" + name)
        image.build(app)
        sb = modal.Sandbox.create("/opt/venv/bin/python", "-u", "/grasp/native.py", "/flux/runs/" + ref,
            app=app, image=image, gpu=GPU, cpu=4, memory=65536, timeout=CAP_SECONDS,
            volumes={"/flux": volume}, block_network=True,
            env={"PYTHONPATH": "/team", "F3_NATTEN_BACKEND": "flex-fna", "HF_HUB_OFFLINE": "1",
                 "TRANSFORMERS_OFFLINE": "1", "NVIDIA_DRIVER_CAPABILITIES": "all",
                 "HOME": "/scratch/home", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"})
        meta = dict(run=ref, app=app.app_id, sandbox=sb.object_id, cap_s=CAP_SECONDS, gpu=GPU,
                    image=image.object_id, policy_image=PINNED_POLICY_IMAGE,
                    code=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    sources={n: digest(HERE / n) for n in ["native.py", "guard.py", "rollout.py", "protocol.json"]})
        (out / "launch.json").write_text(json.dumps(meta, indent=2))
        def drain(stream, name):
            with (out / name).open("w") as f:
                for line in stream:
                    print(line, end="", flush=True)
                    f.write(line)
                    f.flush()
        try:
            with ThreadPoolExecutor(2) as pool:
                workers = [pool.submit(drain, sb.stdout, "log.jsonl"), pool.submit(drain, sb.stderr, "stderr.txt")]
                sb.wait(raise_on_termination=False)
                for w in workers:
                    w.result()
        finally:
            sb.terminate()
            meta["exit"] = sb.returncode
            (out / "launch.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["cache", "pack", "calibration", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
