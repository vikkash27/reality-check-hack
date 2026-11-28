"""Replay the ten Linux parents on their original CPU renderer."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from .launch import ROOT, VOLUME

RENDER_IMAGE = "im-2WNdg4kR2XXYrqfVsXQf2H"
CHAMPION = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"


def launch(local, root, run):
    ledger = local / "scale-public/v1/ledger"
    seeds = [
        p.name
        for p in sorted((root / "samples").iterdir())
        if json.loads((ledger / (p.name + ".json")).read_bytes()).get(
            "collector_platform"
        )
        == "linux-amd64-osmesa"
    ]
    with (
        TemporaryDirectory() as tmp,
        modal.App("dex12-grasp-linux-replay").run() as app,
    ):
        image = modal.Image.from_id(RENDER_IMAGE)
        # Use only tracked code from the champion and the label dependencies.
        champion = Path(tmp) / "champion"
        champion.mkdir()
        archive = subprocess.Popen(["git", "archive", CHAMPION], stdout=subprocess.PIPE)
        subprocess.run(
            ["tar", "-xf", "-", "-C", str(champion)], stdin=archive.stdout, check=True
        )
        if archive.wait():
            raise ValueError("Champion archive failed")
        image = image.add_local_dir(champion, "/champion")
        for name in ("data_pipeline", "training", "rc_sdk"):
            image = image.add_local_dir(
                ROOT / name,
                "/src/" + name,
                ignore=["**/__pycache__/**", "**/evidence/**"],
            )
        image = image.add_local_dir(
            local / "contestant-pack/engine",
            "/pack/engine",
            ignore=["**/__pycache__/**"],
        )
        image = image.add_local_file(
            local / "contestant-pack/PUBLISHED_FROM", "/pack/PUBLISHED_FROM"
        )
        script = """from pathlib import Path
import json,sys
from training.flux_grasp_localisation.labels import replay
base=Path(sys.argv[1]); print(json.dumps([r for seed in sys.argv[2:] for r in replay(base/seed)]), flush=True)
"""
        sb = modal.Sandbox.create(
            "python",
            "-c",
            script,
            f"/volume/runs/flux-grasp-localisation/{run}/samples",
            *seeds,
            app=app,
            image=image,
            block_network=True,
            cpu=3,
            memory=6144,
            timeout=600,
            env={
                "PYTHONPATH": "/src:/src/rc_sdk:/champion",
                "RC_ENGINE_DIR": "/pack/engine",
                "RC_SAFETY_STOP": "enforce",
            },
            volumes={
                "/volume": modal.Volume.from_name(VOLUME, environment_name="main")
            },
        )
        print(sb.object_id, flush=True)
        result = sb.stdout.read()
        sb.wait()
        if sb.returncode:
            raise RuntimeError(sb.stderr.read())
        rows = json.loads(result)
        if len(rows) != 2 * len(seeds):
            raise ValueError("Incomplete Linux replay")
        (root / "labels-linux.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    a = p.parse_args()
    launch(a.local, a.root, a.run)
