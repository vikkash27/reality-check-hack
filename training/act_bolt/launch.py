"""Launch one bounded offline sandbox and retain its identity and output."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import modal

from .spec import IMAGE, VOLUME

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def launch(stage, run, cache, evidence, fit_run=None):
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    if not run.isalnum() or not cache.isalnum():
        raise ValueError("Use distinct alphanumeric run identifiers")
    base = "/volume/runs/act-bolt"
    cache_dir = f"{base}/{cache}/windows"
    remote = f"{base}/{run}"
    evidence.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "training" / "act_bolt"
        pkg.mkdir(parents=True)
        (pkg.parent / "__init__.py").touch()
        for src in [*HERE.glob("*.py"), HERE / "parents.json"]:
            shutil.copyfile(src, pkg / src.name)
        scripts = Path(tmp) / "scripts"
        scripts.mkdir()
        for name in ("selftest.py", "make_example_weights.py"):
            shutil.copyfile(ROOT / "scripts" / name, scripts / name)
        shutil.copytree(ROOT / "scripts/sample_obs", scripts / "sample_obs")
        (Path(tmp) / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "contract": "v0",
                    "entry_point": "training.act_bolt.participant:Participant",
                }
            )
        )
        img = modal.Image.from_registry(
            IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
        ).add_local_dir(tmp, "/team")
        if stage == "diagnose":
            if not fit_run or not fit_run.isalnum():
                raise ValueError("Diagnostics require an existing fit run identifier")
            args = [
                "training.act_bolt.diagnose",
                cache_dir,
                f"{base}/{fit_run}",
                remote,
            ]
        elif stage == "prep":
            args = ["training.act_bolt.data", "/volume", cache_dir]
        else:
            args = ["training.act_bolt.fit", cache_dir, remote]
        timeout = 6600 if stage == "fit" else 600
        with (
            modal.enable_output(),
            modal.App(f"dex12-act-{run}").run(environment_name="main") as app,
        ):
            img.build(app)
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "-m",
                *args,
                app=app,
                image=img,
                workdir="/team",
                timeout=timeout,
                gpu="RTX-PRO-6000" if stage == "fit" else None,
                cpu=(2, 4),
                memory=(8192, 16384),
                block_network=True,
                volumes={"/volume": volume},
                env={
                    "PYTHONPATH": "/team",
                    "OMP_NUM_THREADS": "2",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            )
            receipt = {
                "stage": stage,
                "run": run,
                "cache": cache,
                "sandbox": sb.object_id,
                "app": app.app_id,
                "image": IMAGE,
                "modal_image": img.object_id,
                "timeout_s": timeout,
                "code": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                "remote": remote,
                "volume": VOLUME,
            }
            (evidence / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(receipt, flush=True)
            for line in sb.stdout:
                print(line, end="", flush=True)
            sb.wait(raise_on_termination=False)
            err = sb.stderr.read()
            (evidence / "stderr.log").write_text(err)
            print(err, flush=True)
            if sb.returncode:
                raise SystemExit(sb.returncode)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prep", "fit", "diagnose"])
    p.add_argument("run")
    p.add_argument("cache")
    p.add_argument("evidence", type=Path)
    p.add_argument("--fit-run")
    launch(**vars(p.parse_args()))
