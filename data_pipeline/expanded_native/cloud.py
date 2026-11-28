"""Bounded CPU collection with immutable Modal archives and verified readback."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
VOLUME = "reality-check-flux3-pilot"
OWNER = "vikkash27"
REPO = Path(__file__).resolve().parents[2]
SOURCE_DIRS = ("configs", "data_pipeline", "training", "evaluation", "policy", "rc_sdk")
FAMILIES = ("mixed", "nut", "assembly", "thin_washer", "leaning_bolt", "ordered", "bolt_then_nut")
SMOKE = """
import io, json
import mujoco, numpy as np
from PIL import Image, __version__ as pillow_version
model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="box" size=".1 .1 .1"/></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, height=48, width=64) as renderer:
    renderer.update_scene(data)
    pixels = renderer.render()
wire = io.BytesIO()
Image.fromarray(pixels).save(wire, format='JPEG')
decoded = np.asarray(Image.open(io.BytesIO(wire.getvalue())).convert('RGB'))
assert decoded.shape == (48, 64, 3)
assert decoded.dtype == np.uint8
print(json.dumps(dict(mujoco=mujoco.__version__, numpy=np.__version__, pillow=pillow_version, jpeg_bytes=len(wire.getvalue()), decoded_shape=list(decoded.shape))))
"""


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def upload_verified(volume, local, remote):
    """An existing content address is reusable only when its bytes match."""
    try:
        with volume.batch_upload() as batch:
            batch.put_file(local, remote)
    except FileExistsError:
        pass
    returned = hashlib.sha256()
    for block in volume.read_file(remote):
        returned.update(block)
    if returned.hexdigest() != digest(local):
        raise ValueError("Modal readback mismatch for " + remote)


def source_identity(root, revision):
    files = {}
    for name in SOURCE_DIRS:
        for path in sorted((root / name).rglob("*")):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix != ".pyc"
            ):
                files[str(path.relative_to(root))] = digest(path)
    return {
        "commit": revision,
        "files": files,
        "files_sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
    }


def run_shard(job, prefix, provenance):
    """Runs inside a single-use CPU container and publishes its own receipt."""
    import modal

    started = time.monotonic()
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with tempfile.TemporaryDirectory(prefix="expanded-native-") as tmp:
        root = Path(tmp)
        out = root / "episodes"
        out.mkdir()
        env = dict(
            os.environ, EXPANDED_NATIVE_CODE_REVISION=provenance["code"]["commit"]
        )
        actual_code = source_identity(Path("/src"), provenance["code"]["commit"])
        source_matches = actual_code["files_sha256"] == provenance["code"]["files_sha256"]
        smoke = subprocess.run(
            [sys.executable, "-c", SMOKE],
            cwd="/src",
            env=env,
            text=True,
            capture_output=True,
            timeout=45,
            check=False,
        )
        (out / "renderer-smoke.stdout").write_text(smoke.stdout)
        (out / "renderer-smoke.stderr").write_text(smoke.stderr)
        command = [
            sys.executable,
            "-m",
            "data_pipeline.expanded_native.collect",
            "--out",
            str(out / "data"),
            "--family",
            job["family"],
            "--seeds",
            *[str(seed) for seed in job["seeds"]],
        ]
        for option in ("extern", "weights"):
            if provenance.get(option):
                command.extend(["--" + option, "/" + option])
        status = "renderer_failed"
        exit_code = smoke.returncode
        if not source_matches:
            status, exit_code = "source_snapshot_mismatch", None
        elif smoke.returncode == 0:
            with (
                (out / "collector.stdout").open("w") as stdout,
                (out / "collector.stderr").open("w") as stderr,
            ):
                try:
                    result = subprocess.run(
                        command,
                        cwd="/src",
                        env=env,
                        stdout=stdout,
                        stderr=stderr,
                        timeout=provenance["timeout_s"] - 90,
                        check=False,
                    )
                    exit_code = result.returncode
                    status = "completed" if exit_code == 0 else "collector_failed"
                except subprocess.TimeoutExpired:
                    exit_code = None
                    status = "collector_timeout"
        record = {
            "job": job,
            "status": status,
            "collector_exit_code": exit_code,
            "command": command,
            "provenance": provenance,
            "source_snapshot_verified": source_matches,
            "actual_source_files_sha256": actual_code["files_sha256"],
            "renderer": os.environ["MUJOCO_GL"],
            "renderer_smoke": json.loads(smoke.stdout)
            if smoke.returncode == 0
            else None,
            "wall_s": time.monotonic() - started,
            "function_call_id": modal.current_function_call_id(),
            "task_id": modal.current_input_id(),
        }
        if status == "completed":
            report = json.loads((out / "data" / "report.json").read_text())
            record["dataset"] = {
                field: report[field]
                for field in (
                    "manifest_sha256",
                    "accepted",
                    "windows",
                    "coverage",
                    "train_scene_groups",
                )
            }
        write_json(out / "cloud-record.json", record)
        archive = root / "shard.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(out, arcname="episodes")
        sha = digest(archive)
        kind = "shards" if status == "completed" else "diagnostics"
        remote = f"{prefix}/{kind}/{sha}.tar.gz"
        upload_verified(volume, archive, remote)
        record["archive"] = {
            "path": remote,
            "sha256": sha,
            "bytes": archive.stat().st_size,
            "readback_verified": True,
        }
        receipt = root / "receipt.json"
        write_json(receipt, record)
        receipt_sha = digest(receipt)
        receipt_path = f"{prefix}/receipts/{receipt_sha}.json"
        upload_verified(volume, receipt, receipt_path)
        return {
            "path": receipt_path,
            "sha256": receipt_sha,
            "volume": VOLUME,
            "receipt": record,
        }


def validate_plan(path):
    rows = json.loads(path.read_text())
    if isinstance(rows, dict):
        rows = rows["jobs"]
    if not 1 <= len(rows) <= 48:
        raise ValueError("A wave must contain 1–48 bounded shard jobs")
    seen = set()
    jobs = []
    for index, row in enumerate(rows):
        family, seeds = row["family"], row["seeds"]
        if family not in FAMILIES or not 1 <= len(seeds) <= 8:
            raise ValueError("Expected a registered native family with 1–8 seeds per shard")
        if any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError("Seeds must be non-negative integers")
        # Each seed identifies one physical-scene lease, including all retries
        # and instruction forks. Cross-family reuse would fail release grouping.
        keys = set(seeds)
        if len(keys) != len(seeds) or seen.intersection(keys):
            raise ValueError("Duplicate family/seed lease")
        seen.update(keys)
        jobs.append({"id": f"shard-{index:03d}", "family": family, "seeds": seeds})
    return jobs


def launch(args):
    # Mount a private snapshot so edits by other data owners cannot change a job in flight.
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    with tempfile.TemporaryDirectory(prefix="expanded-native-source-") as temp:
        snapshot = Path(temp)
        for name in SOURCE_DIRS:
            shutil.copytree(
                REPO / name,
                snapshot / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        launch_snapshot(args, snapshot, revision)


def launch_snapshot(args, snapshot, revision):
    jobs = validate_plan(args.plan)
    pack_root = args.engine_dir.resolve().parent
    if (pack_root / "PUBLISHED_FROM").read_text().strip() != PACK:
        raise ValueError("Expanded native collection requires participant pack " + PACK)
    if not re.fullmatch(r"datasets/expanded-native/[a-zA-Z0-9._-]+", args.prefix):
        raise ValueError("Use an explicit expanded-native dataset revision")
    provenance = {
        "pack": PACK,
        "engine_lock_sha256": digest(args.engine_dir / "uv.lock"),
        "engine_files": {
            str(path.relative_to(args.engine_dir)): digest(path)
            for path in sorted((args.engine_dir / "rc_engine").rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        },
        "code": source_identity(snapshot, revision),
        "timeout_s": args.timeout,
        "extern": bool(args.extern),
        "weights": bool(args.weights),
        "resources": {"cpu": 3, "memory_mib": 6144, "max_containers": args.workers},
    }
    if args.dry_run:
        print(
            json.dumps(
                {"jobs": jobs, "prefix": args.prefix, "provenance": provenance},
                indent=2,
            )
        )
        return
    import modal

    profiles = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "modal", "profile", "list", "--json"], text=True
        )
    )
    if not any(row["active"] and row["workspace"] == OWNER for row in profiles):
        raise ValueError("Select the configured vikkash27 Modal workspace")
    args.out.mkdir(parents=True, exist_ok=False)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "git", "libosmesa6", "libegl1", "libgl1", "libgl1-mesa-dri", "libglib2.0-0"
        )
        .pip_install(
            "mujoco==4.0.1",
            "numpy==2.4.6",
            "pillow==13.0.0",
            "opencv-python-headless==4.13.0.92",
        )
        .env(
            {
                "MUJOCO_GL": args.renderer,
                "PYOPENGL_PLATFORM": args.renderer,
                "GALLIUM_DRIVER": "llvmpipe",
                "LIBGL_ALWAYS_SOFTWARE": "1",
                "EGL_PLATFORM": "surfaceless",
                "LP_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "RC_SAFETY_STOP": "enforce",
                "RC_ENGINE_DIR": "/pack/engine",
                "PYTHONPATH": "/src:/src/rc_sdk",
                "RC_WEIGHTS_DIR": "/weights",
                "EXPANDED_NATIVE_EXTERN": "/extern",
            }
        )
        .add_local_dir(
            args.engine_dir, "/pack/engine", ignore=["**/__pycache__/**", ".venv/**"]
        )
        .add_local_file(pack_root / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM")
    )
    for name in SOURCE_DIRS:
        image = image.add_local_dir(
            snapshot / name, "/src/" + name, ignore=["**/__pycache__/**"]
        )
    for name in ("extern", "weights"):
        directory = getattr(args, name)
        if directory:
            image = image.add_local_dir(
                directory, "/" + name, ignore=["**/__pycache__/**"]
            )
    app = modal.App("rc-expanded-native-" + args.out.name)
    remote = app.function(
        image=image,
        cpu=(3, 3),
        memory=(6144, 6144),
        max_containers=args.workers,
        single_use_containers=True,
        scaledown_window=2,
        timeout=args.timeout,
        retries=0,
        include_source=False,
    )(run_shard)
    with modal.enable_output(), app.run(environment_name="main"):
        provenance["modal_image_id"] = image.object_id
        write_json(
            args.out / "launch.json",
            {
                "app_id": app.app_id,
                "jobs": jobs,
                "provenance": provenance,
                "prefix": args.prefix,
            },
        )

        def collect(job):
            handle = remote.spawn(job, args.prefix, provenance)
            write_json(
                args.out / (job["id"] + ".call.json"),
                {
                    "call_id": handle.object_id,
                    "job": job,
                },
            )
            result = handle.get()
            write_json(args.out / (job["id"] + ".ready.json"), result)
            print(job["id"], result["receipt"]["status"], result["path"], flush=True)
            return result

        errors = []
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(collect, job): job for job in jobs}
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result["receipt"]["status"] != "completed":
                        errors.append(
                            {
                                "job": futures[future],
                                "error": result["receipt"]["status"],
                                "receipt": result["path"],
                            }
                        )
                except Exception as exc:  # noqa: BLE001 -- preserve independent remote failures
                    item = {"job": futures[future], "error": repr(exc)}
                    errors.append(item)
                    print(json.dumps(item), flush=True)
        write_json(args.out / "closed.json", {"settled": True, "errors": errors})
    if errors:
        raise SystemExit(1)


def publish_release(args):
    """Publish one complete audited learner release as a content-addressed archive."""
    import modal

    if not re.fullmatch(r"datasets/expanded-native/[a-zA-Z0-9._-]+", args.prefix):
        raise ValueError("Use an explicit expanded-native dataset revision")
    root = args.release
    report = json.loads((root / "report.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        report["manifest_sha256"] != digest(root / "manifest.json")
        or not report["n_accepted"]
    ):
        raise ValueError("Invalid release report")
    files = ["manifest.json", "report.json"]
    for row in manifest["windows"]:
        name = row["file"]
        if Path(name).name != name or digest(root / name) != row["sha256"]:
            raise ValueError(f"Invalid release window {name}")
        files.append(name)
    if len(files) != report["n_windows"] + 2 or len(set(files)) != len(files):
        raise ValueError("Unexpected release membership")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with tempfile.TemporaryDirectory(prefix="expanded-native-release-") as temp:
        folder = Path(temp)
        archive = folder / "train.tar"
        with tarfile.open(archive, "w") as tar:
            for name in sorted(files):
                path = root / name
                info = tar.gettarinfo(str(path), arcname=f"train/{name}")
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
        checksum = digest(archive)
        remote = f"{args.prefix}/releases/{checksum}.tar"
        upload_verified(volume, archive, remote)
        receipt = {
            "status": "learner_release",
            "volume": VOLUME,
            "catalog": str(root.name),
            "accepted": report["n_accepted"],
            "attempted": report["n_attempted"],
            "windows": report["n_windows"],
            "manifest_sha256": report["manifest_sha256"],
            "report_sha256": digest(root / "report.json"),
            "archive": {
                "path": remote,
                "sha256": checksum,
                "bytes": archive.stat().st_size,
                "readback_verified": True,
            },
        }
        file = folder / "receipt.json"
        write_json(file, receipt)
        remote_receipt = f"{args.prefix}/receipts/{digest(file)}.json"
        upload_verified(volume, file, remote_receipt)
    print(json.dumps({"path": remote_receipt, **receipt}, indent=2))


def readback(args):
    import modal

    if not re.fullmatch(
        r"datasets/expanded-native/[a-zA-Z0-9._-]+/receipts/[a-f0-9]{64}\.json",
        args.receipt,
    ):
        raise ValueError("Expected an immutable expanded-native receipt path")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    raw = b"".join(volume.read_file(args.receipt))
    if hashlib.sha256(raw).hexdigest() != Path(args.receipt).stem:
        raise ValueError("Receipt content address failed")
    receipt = json.loads(raw)
    args.out.mkdir(parents=True, exist_ok=False)
    archive = args.out / "shard.tar.gz"
    with archive.open("wb") as stream:
        for block in volume.read_file(receipt["archive"]["path"]):
            stream.write(block)
    if digest(archive) != receipt["archive"]["sha256"]:
        raise ValueError("Archive readback failed")
    (args.out / "receipt.json").write_bytes(raw)
    print(
        json.dumps(
            {
                "verified": True,
                "archive": str(archive),
                "receipt": str(args.out / "receipt.json"),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    send = commands.add_parser("launch")
    send.add_argument("--engine-dir", type=Path, required=True)
    send.add_argument("--plan", type=Path, required=True)
    send.add_argument("--out", type=Path, required=True)
    send.add_argument("--extern", type=Path)
    send.add_argument("--weights", type=Path)
    send.add_argument("--prefix", default="datasets/expanded-native/v1")
    send.add_argument("--renderer", choices=("osmesa", "egl"), default="osmesa")
    send.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    send.add_argument("--timeout", type=int, default=1200, metavar="SECONDS")
    send.add_argument("--dry-run", action="store_true")
    publish = commands.add_parser("publish-release")
    publish.add_argument("release", type=Path)
    publish.add_argument("--prefix", default="datasets/expanded-native/v1")
    check = commands.add_parser("readback")
    check.add_argument("receipt")
    check.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "launch":
        if not 180 <= args.timeout <= 1800:
            parser.error("--timeout must be between 180 and 1800 seconds")
        launch(args)
    elif args.command == "publish-release":
        publish_release(args)
    else:
        readback(args)


if __name__ == "__main__":
    main()
