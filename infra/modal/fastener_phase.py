"""Launch once with one RTX PRO 6000 and a fixed sub-20-minute allocation."""

import argparse
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from infra.modal.pilot import GPU, make_image
from infra.modal.stage_flux import VOLUME
from training.modal_pilot import PINNED_FLUX_BASE_SHA, PINNED_POLICY_IMAGE
from training.playground_fit_data import sha256

ROOT = Path(__file__).resolve().parents[2]
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
CLASSICAL = "0e7093872f5d566e50d3d9917dfa797b77c45910"
CAP = 1000


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def launch(args):
    import modal

    if (args.pack / "PUBLISHED_FROM").read_text().strip() != PACK:
        raise ValueError("Wrong practice pack")
    if sha256(args.pack / "engine/uv.lock") != sha256(
        args.cache / "pilot/engine/uv.lock"
    ):
        raise ValueError("Cached engine dependencies differ")
    calibration = {
        "config.json": "1b26003df8de81bf0759dc4ce33142e23464eaf5350ada084bf5274695da6ef5",
        "calibration.npz": "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060",
    }
    if any(sha256(args.calibration / name) != val for name, val in calibration.items()):
        raise ValueError("Classical calibration mismatch")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    if not any(
        e.path.endswith("/inventory.json")
        for e in volume.listdir("models/" + PINNED_FLUX_BASE_SHA)
    ):
        raise ValueError("Missing staged base")
    name = "fastener-phase-" + uuid.uuid4().hex[:12]
    out = args.output / name
    out.mkdir(parents=True, exist_ok=False)
    remote = "runs/" + name
    record = dict(
        run_id=name,
        code_revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        pack=PACK,
        classical=CLASSICAL,
        calibration=calibration,
        image=PINNED_POLICY_IMAGE,
        volume=VOLUME,
        base=PINNED_FLUX_BASE_SHA,
        remote=remote,
        gpu=GPU,
        timeout_s=CAP,
        automatic_retries=0,
        data_manifest_sha256=sha256(args.inputs / "manifest.json"),
    )
    write(out / "launch.json", record)
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        team = temp / "team"
        team.mkdir()
        for d in ["training", "policy", "data_pipeline"]:
            (team / d).mkdir()
        files = [
            "training/__init__.py",
            "policy/__init__.py",
            "policy/actions.py",
            "data_pipeline/__init__.py",
            "data_pipeline/command_labels.py",
            "training/flux_goals.py",
            "training/flux_pilot_step.py",
            "training/playground_fit_data.py",
            "training/playground_fit.py",
            "training/modal_pilot.py",
        ]
        files.extend(
            str(p.relative_to(ROOT))
            for p in (ROOT / "training/fastener_phase").glob("*.py")
        )
        for rel in files:
            dst = team / rel
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / rel, dst)
        record["team_sources"] = {f: sha256(team / f) for f in files}
        pins = json.loads(
            (ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json").read_text()
        )
        for rel, digest in pins.items():
            if rel.startswith("flux_action/"):
                src = args.cache / "source" / rel
                if sha256(src) != digest:
                    raise ValueError("Pinned native source changed: " + rel)
                (team / rel).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src, team / rel)
        write(
            team / "manifest.json",
            dict(
                schema_version=3,
                contract="v0",
                entry_point="training.fastener_phase.policy:FastenerPolicy",
            ),
        )
        shutil.copytree(
            args.pack / "starter/scripts",
            team / "scripts",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        with (temp / "classical.tar").open("wb") as f:
            subprocess.run(
                ["git", "archive", CLASSICAL], cwd=ROOT, stdout=f, check=True
            )
        with tarfile.open(temp / "classical.tar") as archive:
            archive.extractall(temp / "classical", filter="data")
        base = modal.Image.from_registry(
            PINNED_POLICY_IMAGE,
            setup_dockerfile_commands=["USER root", "ENTRYPOINT []"],
        )
        image = (
            make_image(base, args.cache)
            .add_local_dir(team, "/team")
            .add_local_dir(temp / "classical", "/classical")
        )
        image = image.add_local_dir(
            args.pack / "engine",
            "/current/engine",
            ignore=["**/__pycache__/**", "**/*.pyc"],
        )
        image = image.add_local_dir(args.inputs, "/inputs")
        for f in calibration:
            image = image.add_local_file(args.calibration / f, "/calibration/" + f)
        with modal.App("reality-check-fastener-phase").run(
            environment_name="main"
        ) as app:
            image.build(app)
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "-m",
                "training.fastener_phase.fit",
                "/flux/" + remote,
                "/inputs",
                app=app,
                image=image,
                gpu=GPU,
                cpu=4,
                memory=65536,
                timeout=CAP,
                volumes={"/flux": volume},
                block_network=True,
                env=dict(
                    PYTHONPATH="/team",
                    F3_NATTEN_BACKEND="flex-fna",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    NVIDIA_DRIVER_CAPABILITIES="all",
                    HOME="/tmp",
                    PYTHONDONTWRITEBYTECODE="1",
                    OMP_NUM_THREADS="2",
                ),
            )
            tick = time.monotonic()
            record.update(
                sandbox=sb.object_id, app=app.app_id, image_id=image.object_id
            )
            write(out / "launch.json", record)
            print(json.dumps(record), flush=True)

            def drain(stream, path):
                with path.open("w") as f:
                    for line in stream:
                        f.write(line)
                        f.flush()
                        print(line, end="", flush=True)

            try:
                with ThreadPoolExecutor(2) as pool:
                    jobs = [
                        pool.submit(drain, stream, out / file)
                        for stream, file in [
                            (sb.stdout, "stdout.log"),
                            (sb.stderr, "stderr.log"),
                        ]
                    ]
                    sb.wait(raise_on_termination=False)
                    for job in jobs:
                        job.result()
                record["exit"] = sb.returncode
            finally:
                sb.terminate()
                record["client_s"] = time.monotonic() - tick
                write(out / "launch.json", record)
    # Retrieve compact artifacts. Full decision JPEGs and traces are immutable on the volume.
    for f in [
        "episodes.json",
        "report.json",
        "probes.json",
        "commands.json",
        "recipe.json",
        "head.safetensors",
        "state.safetensors",
    ]:
        try:
            (out / f).write_bytes(b"".join(volume.read_file(remote + "/" + f)))
        except modal.exception.NotFoundError:
            if record.get("exit") == 0:
                raise
    return record.get("exit", 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["pack", "cache", "inputs", "output", "calibration"]:
        p.add_argument("--" + k, type=Path, required=True)
    raise SystemExit(launch(p.parse_args()))
