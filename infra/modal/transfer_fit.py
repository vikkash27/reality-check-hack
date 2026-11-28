"""Launch a single offline RTX PRO 6000 experiment against a frozen six-view transfer panel."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

from infra.modal.pilot import GPU, make_image, save, stage
from infra.modal.stage_flux import REVISION, VOLUME
from training.modal_pilot import PINNED_POLICY_IMAGE

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def launch(args):
    import modal

    if not 1 <= args.timeout <= 900 or not 1 <= args.steps <= 800:
        raise ValueError("Exceeded bounded experiment settings")
    profiles = json.loads(
        subprocess.check_output(["modal", "profile", "list", "--json"])
    )
    if not any(p["active"] and p["workspace"] == "vikkash27" for p in profiles):
        raise RuntimeError("Unexpected Modal workspace")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    if not any(
        e.path.endswith("/inventory.json") for e in volume.listdir("models/" + REVISION)
    ):
        raise ValueError("Missing pinned base inventory")
    name = "transfer-fit-" + uuid.uuid4().hex[:12]
    local = args.out / name
    local.mkdir(parents=True, exist_ok=False)
    remote = "runs/" + name
    record = {
        "run_id": name,
        "base": REVISION,
        "volume": VOLUME,
        "remote": remote,
        "steps": args.steps,
        "gpu": GPU,
        "sandbox_timeout": args.timeout,
        "network_blocked": True,
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
        ).strip(),
        "policy_image": PINNED_POLICY_IMAGE,
        "inputs": [
            {"path": str(p), "sha256": digest(p / "manifest.json")}
            for p in (args.legacy, args.novel)
        ],
    }
    save(local / "launch.json", record)
    print("Evidence", local, flush=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        pack = stage(args.pack, args.archive, tmp)
        if pack["v13_image"] != PINNED_POLICY_IMAGE:
            raise ValueError("Pack image pin mismatch")
        record["pack"] = pack
        packaged = tmp / "source"
        packaged.mkdir()
        source_files = {}
        for wildcard in (
            "training/*.py",
            "data_pipeline/__init__.py",
            "data_pipeline/command_labels.py",
            "data_pipeline/sim/__init__.py",
            "data_pipeline/sim/engine.py",
            "policy/__init__.py",
            "policy/actions.py",
        ):
            for path in ROOT.glob(wildcard):
                rel = path.relative_to(ROOT)
                dst = packaged / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dst)
                source_files[str(rel)] = digest(dst)
        # Use the pinned native source from the verified v1 actual-model gate.
        pins = json.loads(
            (ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json").read_text()
        )
        for rel, sha in pins.items():
            if rel.startswith("flux_action/"):
                src = args.native / rel
                if digest(src) != sha:
                    raise ValueError(f"Changed native training source {rel}")
                dst = packaged / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        for path in args.world.glob("*.py"):
            dest = packaged / "data_pipeline/transfer_world" / path.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
            source_files[str(dest.relative_to(packaged))] = digest(dest)
        record["training_and_world_sha256"] = source_files
        record["native_source_manifest_sha256"] = digest(
            ROOT / "infra/modal/evidence/flux-fit-v1/source_manifest.json"
        )
        (packaged / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 3,
                    "contract": "v0",
                    "entry_point": "training.transfer_fit_policy:TransferPolicy",
                }
            )
        )
        shutil.copytree(
            args.pack / "starter/scripts",
            packaged / "scripts",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        base = modal.Image.from_registry(
            PINNED_POLICY_IMAGE,
            setup_dockerfile_commands=["USER root", "ENTRYPOINT []"],
        )
        image = make_image(base, tmp).add_local_dir(packaged, "/team")
        # Bundle thousands of tiny NumPy samples to avoid per-file mount latency.
        for label, panel in (("legacy", args.legacy), ("novel", args.novel)):
            archive = tmp / (label + ".tar")
            with tarfile.open(archive, "w") as tar:
                files = [
                    "manifest.json",
                    *(
                        w["file"]
                        for w in json.loads((panel / "manifest.json").read_text())[
                            "windows"
                        ]
                    ),
                ]
                for f in files:
                    if Path(f).name != f:
                        raise ValueError("Unexpected nested sample path")
                    tar.add(panel / f, arcname=f)
            image = image.add_local_file(archive, "/inputs/" + archive.name)
        world_hashes = json.loads((args.novel / "manifest.json").read_text())["source"][
            "source_sha256"
        ]
        for rel, digest_value in world_hashes.items():
            if (
                rel.startswith("world/")
                and digest(args.world / Path(rel).name) != digest_value
            ):
                raise ValueError("Teacher and rollout world revisions differ")

        with modal.App("reality-check-transfer-fit").run(
            environment_name="main"
        ) as app:
            image.build(app)
            record["image_id"] = image.object_id
            record["app_id"] = app.app_id
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "-m",
                "training.transfer_fit",
                "--weights",
                "/flux/models/" + REVISION,
                "--legacy",
                "/inputs/legacy.tar",
                "--novel",
                "/inputs/novel.tar",
                "--steps",
                str(args.steps),
                "--output",
                "/flux/" + remote,
                "--rollout",
                "transfer",
                app=app,
                image=image,
                gpu=GPU,
                cpu=4,
                memory=65536,
                timeout=args.timeout,
                volumes={"/flux": volume},
                block_network=True,
                env={
                    "PYTHONPATH": "/team",
                    "F3_NATTEN_BACKEND": "flex-fna",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "NVIDIA_DRIVER_CAPABILITIES": "all",
                    "HOME": "/tmp",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "OMP_NUM_THREADS": "2",
                },
            )
            start = time.monotonic()
            record["sandbox_id"] = sb.object_id
            save(local / "launch.json", record)
            try:
                with (local / "stdout.log").open("w") as log:
                    for line in sb.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                sb.wait(raise_on_termination=False)
                record["exit_code"] = sb.returncode
                error = sb.stderr.read()
                (local / "stderr.log").write_text(error)
                if sb.returncode:
                    print(error[-6000:], flush=True)
            finally:
                sb.terminate()
                record["wall_s"] = time.monotonic() - start
                save(local / "launch.json", record)
    # Preserve both successful and failed experiments. Keep the model on the private volume.
    for entry in volume.listdir(remote, recursive=True):
        if entry.path.endswith(".json"):
            dest = local / Path(entry.path).relative_to(remote)
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(b"".join(volume.read_file(entry.path)))
    if record["exit_code"] or not (local / "report.json").is_file():
        raise SystemExit("Incomplete experiment; see evidence")
    gate = (local / "stdout.log").read_text().strip().splitlines()[-1]
    if gate != "ALL PASS":
        raise RuntimeError("Actual model self-test did not return ALL PASS")
    return local


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("legacy", "novel", "native", "world", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--pack", type=Path, default=Path.home() / "Downloads/reality-check-practice"
    )
    p.add_argument(
        "--archive",
        type=Path,
        default=Path.home() / "Downloads/reality-check-contestant-pack.zip",
    )
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--steps", type=int, default=300)
    launch(p.parse_args())
