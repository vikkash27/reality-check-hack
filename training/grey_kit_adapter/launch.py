"""Run one network-isolated Modal sandbox on the staged FLUX volume, with no retries."""

import argparse
import json
import shutil
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from infra.modal.pilot import GPU, make_image
from infra.modal.stage_flux import VOLUME
from training.grey_kit_adapter.prepare import MANIFEST, PACK, sha, write
from training.modal_pilot import PINNED_FLUX_BASE_SHA, PINNED_POLICY_IMAGE

ROOT = Path(__file__).resolve().parents[2]
CAP = 540


def launch(args):
    import modal

    pilot, cache, pack, panel = args.pilot, args.cache, args.pack, args.panel
    admission = json.loads((pilot / "READY.json").read_text())
    assert (
        sha(pilot / "windows-v2/manifest.json")
        == MANIFEST
        == admission["manifest_sha256"]
    )
    assert (pack / "PUBLISHED_FROM").read_text().strip() == PACK
    assert sha(pack / "engine/uv.lock") == sha(cache / "pilot/engine/uv.lock")
    plan = json.loads((pilot / "seed-plan.json").read_text())
    assert (
        sha(pilot / "seed-plan.json")
        == json.loads((panel / "panel.json").read_text())["seed_plan_sha256"]
    )
    for folder, hashes in (
        ("source", plan["source_hashes"]),
        ("weights", plan["calibration_hashes"]),
    ):
        for name, expected in hashes.items():
            assert sha(pilot / folder / name) == expected
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    prefix = "models/" + PINNED_FLUX_BASE_SHA
    assert any(e.path.endswith("/inventory.json") for e in volume.listdir(prefix))
    run_id = "grey-kit-dex12-" + uuid.uuid4().hex[:12]
    local = args.output / run_id
    local.mkdir(parents=True, exist_ok=False)
    remote = "runs/" + run_id
    record = {
        "run_id": run_id,
        "volume": VOLUME,
        "remote": remote,
        "gpu": GPU,
        "cap_s": CAP,
        "retries": 0,
        "pack": PACK,
        "image": PINNED_POLICY_IMAGE,
        "base": PINNED_FLUX_BASE_SHA,
        "dataset": MANIFEST,
        "panel_sha256": sha(panel / "panel.json"),
        "classical_sources": plan["source_hashes"],
        "calibration": plan["calibration_hashes"],
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    with tempfile.TemporaryDirectory() as td:
        team = Path(td) / "team"
        files = [
            "training/" + name + ".py"
            for name in (
                "__init__",
                "flux_goals",
                "flux_pilot_step",
                "modal_pilot",
                "playground_fit_data",
                "playground_fit",
            )
        ]
        files += ["data_pipeline/__init__.py", "data_pipeline/command_labels.py"]
        files += [
            str(p.relative_to(ROOT))
            for p in Path(__file__).resolve().parent.glob("*.py")
        ]
        for name in files:
            (team / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, team / name)
        pins = json.loads(
            (ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json").read_text()
        )
        for name, expected in pins.items():
            if name.startswith("flux_action/"):
                src = cache / "source" / name
                assert sha(src) == expected
                (team / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, team / name)
        record["team_sources"] = {f: sha(team / f) for f in files}
        shutil.copytree(
            pack / "starter/scripts",
            team / "scripts",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        write(
            team / "manifest.json",
            {
                "schema_version": 3,
                "contract": "v0",
                "entry_point": "training.grey_kit_adapter.model:GreyKitPolicy",
            },
        )
        write(local / "launch.json", record)
        image = make_image(
            modal.Image.from_registry(
                PINNED_POLICY_IMAGE,
                setup_dockerfile_commands=["USER root", "ENTRYPOINT []"],
            ),
            cache,
        )
        image = (
            image.add_local_dir(team, "/team")
            .add_local_dir(
                pilot / "source", "/classical", ignore=["**/__pycache__/**", "**/*.pyc"]
            )
            .add_local_dir(pilot / "weights", "/calibration")
            .add_local_dir(
                pack / "engine",
                "/current/engine",
                ignore=["**/__pycache__/**", "**/*.pyc"],
            )
            .add_local_dir(panel, "/inputs")
        )
        with modal.App(run_id).run(environment_name="main") as app:
            image.build(app)
            env = {
                "PYTHONPATH": "/team:/classical",
                "F3_NATTEN_BACKEND": "flex-fna",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "NVIDIA_DRIVER_CAPABILITIES": "all",
                "HOME": "/tmp",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "2",
            }
            sandbox = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "-m",
                "training.grey_kit_adapter.fit",
                "/inputs",
                "/flux/" + remote,
                app=app,
                image=image,
                gpu=GPU,
                name=run_id,
                memory=65536,
                cpu=4,
                timeout=CAP,
                volumes={"/flux": volume},
                block_network=True,
                env=env,
            )
            tick = time.monotonic()
            record.update(
                sandbox=sandbox.object_id, app=app.app_id, image_id=image.object_id
            )
            write(local / "launch.json", record)
            print(run_id, sandbox.object_id, flush=True)

            def drain(stream, path):
                with path.open("w") as output:
                    for line in stream:
                        output.write(line)
                        output.flush()
                        print(line, end="", flush=True)

            try:
                with ThreadPoolExecutor(2) as pool:
                    jobs = [
                        pool.submit(drain, stream, local / name)
                        for stream, name in (
                            (sandbox.stdout, "stdout.log"),
                            (sandbox.stderr, "stderr.log"),
                        )
                    ]
                    sandbox.wait(raise_on_termination=False)
                    for job in jobs:
                        job.result()
                record["exit"] = sandbox.returncode
            finally:
                sandbox.terminate()
                record["sandbox_client_wall_s"] = time.monotonic() - tick
                write(local / "launch.json", record)
    for name in ("report.json", "episodes.json", "snapshot/grey-kit.json"):
        try:
            (local / Path(name).name).write_bytes(
                b"".join(volume.read_file(remote + "/" + name))
            )
        except modal.exception.NotFoundError:
            if record.get("exit") == 0:
                raise
    return record["exit"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("pilot", "cache", "pack", "panel", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    raise SystemExit(launch(parser.parse_args()))
