"""Replay immutable collection shards on bounded, single-use native Linux CPU workers."""

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import cloud

PREFIX = r"datasets/expanded-native/[a-zA-Z0-9._-]+"
RECEIPT = re.compile(PREFIX + r"/receipts/[a-f0-9]{64}\.json")
TIMEOUT = 1200


def read_plan(plan):
    inputs = json.loads(plan.read_text())
    if not isinstance(inputs, list) or not inputs:
        raise ValueError(
            "Audit plan must be a nonempty JSON list of collection receipt paths"
        )
    if any(not isinstance(path, str) or not RECEIPT.fullmatch(path) for path in inputs):
        raise ValueError("Every input must be an immutable collection receipt path")
    if len(inputs) != len(set(inputs)):
        raise ValueError("Duplicate collection receipt")
    return inputs


def run_audit(input_receipt, prefix, provenance):
    """Publish a verified audit (or diagnostic) while retaining the original archive."""
    import modal

    start = time.monotonic()
    volume = modal.Volume.from_name(cloud.VOLUME, environment_name="main")
    with tempfile.TemporaryDirectory(prefix="ordered-replay-audit-") as tmp:
        root = Path(tmp)
        logs = root / "audit"
        logs.mkdir()
        stdout, stderr = logs / "audit.stdout", logs / "audit.stderr"
        stdout.touch()
        stderr.touch()
        report_file = logs / "audit.json"
        command = [
            sys.executable,
            "-m",
            "data_pipeline.expanded_native.audit",
            "--out",
            str(report_file),
            str(root / "collection" / "episodes" / "data"),
        ]
        record = {
            "kind": "native_collection_replay_audit",
            "input_receipt": input_receipt,
            "input_receipt_sha256": Path(input_receipt).stem,
            "provenance": provenance,
            "command": command,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "function_call_id": modal.current_function_call_id(),
            "task_id": modal.current_input_id(),
            "exit_code": None,
        }
        audit_text = None
        try:
            actual = cloud.source_identity(Path("/src"), provenance["commit"])
            record["actual_source_files_sha256"] = actual["files_sha256"]
            if actual["files_sha256"] != provenance["source_files_sha256"]:
                raise ValueError("Audit source snapshot mismatch")
            verified = root / "input"
            cloud.readback(argparse.Namespace(receipt=input_receipt, out=verified))
            receipt = json.loads((verified / "receipt.json").read_text())
            archive = receipt["archive"]
            expected_path = (
                input_receipt.split("/receipts/")[0]
                + "/shards/"
                + archive["sha256"]
                + ".tar.gz"
            )
            if receipt["status"] != "completed" or archive["path"] != expected_path:
                raise ValueError("Expected a completed collection shard receipt")
            identity = receipt["provenance"]
            if (
                identity["pack"] != cloud.PACK
                or identity["engine_lock_sha256"] != provenance["engine_lock_sha256"]
                or identity["engine_files"] != provenance["engine_files"]
            ):
                raise ValueError("Audit and original collection engine differ")
            record["collection"] = {
                "job": receipt["job"],
                "archive": archive,
                "manifest_sha256": receipt["dataset"]["manifest_sha256"],
                "code_commit": identity["code"]["commit"],
                "source_files_sha256": identity["code"]["files_sha256"],
            }
            extracted = root / "collection"
            with tarfile.open(verified / "shard.tar.gz", "r:gz") as tar:
                tar.extractall(extracted, filter="data")
            shard = extracted / "episodes" / "data"
            if (
                cloud.digest(shard / "manifest.json")
                != receipt["dataset"]["manifest_sha256"]
            ):
                raise ValueError("Collection manifest differs from its receipt")
            seconds = max(1.0, TIMEOUT - 75 - (time.monotonic() - start))
            with stdout.open("w") as out, stderr.open("w") as err:
                result = subprocess.run(
                    command,
                    cwd="/src",
                    stdout=out,
                    stderr=err,
                    timeout=seconds,
                    check=False,
                )
            record["exit_code"] = result.returncode
            audit_text = report_file.read_text()
            report = json.loads(audit_text)
            manifest_sha = receipt["dataset"]["manifest_sha256"]
            if (
                set(report["shards"]) != {manifest_sha}
                or report["shards"][manifest_sha]["report_sha256"]
                != cloud.digest(shard / "report.json")
                or report["auditor_sha256"] != provenance["auditor_sha256"]
                or report["accepted"] + report["rejected"]
                != receipt["dataset"]["accepted"]
                or result.returncode != int(bool(report["rejected"]))
            ):
                raise ValueError(
                    "Audit result identity or exit status differs from the collection verdicts"
                )
            record["audit_sha256"] = cloud.digest(report_file)
            record["accepted"] = report["accepted"]
            record["rejected"] = report["rejected"]
            record["status"] = "completed"
        except Exception as exc:  # noqa: BLE001 -- retain input, verification and process diagnostics
            record["status"] = (
                "audit_timeout"
                if isinstance(exc, subprocess.TimeoutExpired)
                else "audit_failed"
            )
            record["error"] = f"{type(exc).__name__}: {exc}"
            with stderr.open("a") as stream:
                print(record["error"], file=stream)
        record["wall_s"] = time.monotonic() - start
        cloud.write_json(logs / "audit-record.json", record)
        bundle = root / "audit.tar.gz"
        with tarfile.open(bundle, "w:gz") as tar:
            tar.add(logs, arcname="audit")
        sha = cloud.digest(bundle)
        remote = f"{prefix}/audits/{sha}.tar.gz"
        cloud.upload_verified(volume, bundle, remote)
        record["archive"] = {
            "path": remote,
            "sha256": sha,
            "bytes": bundle.stat().st_size,
            "readback_verified": True,
        }
        file = root / "receipt.json"
        cloud.write_json(file, record)
        address = f"{prefix}/receipts/{cloud.digest(file)}.json"
        cloud.upload_verified(volume, file, address)
        return {
            "path": address,
            "volume": cloud.VOLUME,
            "receipt": record,
            "audit_json": audit_text,
        }


def audit_image(modal, engine, snapshot):
    # Match the dataset collector's pinned Linux CPU stack, including the
    # software GL implementation loaded by native MuJoCo even in headless use.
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
                "MUJOCO_GL": "osmesa",
                "PYOPENGL_PLATFORM": "osmesa",
                "GALLIUM_DRIVER": "llvmpipe",
                "LIBGL_ALWAYS_SOFTWARE": "1",
                "EGL_PLATFORM": "surfaceless",
                "LP_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "RC_SAFETY_STOP": "enforce",
                "RC_ENGINE_DIR": "/pack/engine",
                "PYTHONPATH": "/src:/src/rc_sdk",
            }
        )
        .add_local_dir(engine, "/pack/engine", ignore=["**/__pycache__/**", ".venv/**"])
        .add_local_file(engine.parent / "PUBLISHED_FROM", "/pack/PUBLISHED_FROM")
    )
    for name in cloud.SOURCE_DIRS:
        image = image.add_local_dir(
            snapshot / name, "/src/" + name, ignore=["**/__pycache__/**"]
        )
    return image


def launch(args):
    import modal

    inputs = read_plan(args.plan)
    engine = args.engine_dir.resolve()
    if not re.fullmatch(PREFIX, args.prefix) or not 1 <= args.workers <= 4:
        raise ValueError("Expected a versioned dataset prefix and 1–4 audit workers")
    if (engine.parent / "PUBLISHED_FROM").read_text().strip() != cloud.PACK:
        raise ValueError("Expected the pinned public participant engine")
    profiles = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "modal", "profile", "list", "--json"], text=True
        )
    )
    if not any(row["active"] and row["workspace"] == cloud.OWNER for row in profiles):
        raise ValueError("Select the configured vikkash27 Modal workspace")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=cloud.REPO, text=True
    ).strip()
    with tempfile.TemporaryDirectory(prefix="expanded-native-auditor-source-") as tmp:
        snapshot = Path(tmp)
        for name in cloud.SOURCE_DIRS:
            shutil.copytree(
                cloud.REPO / name,
                snapshot / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        identity = cloud.source_identity(snapshot, revision)
        audit_module = "data_pipeline/expanded_native/audit.py"
        provenance = {
            "pack": cloud.PACK,
            "commit": revision,
            "source_files_sha256": identity["files_sha256"],
            "auditor_sha256": identity["files"][audit_module],
            "launcher_sha256": identity["files"][
                "data_pipeline/expanded_native/audit_cloud.py"
            ],
            "engine_lock_sha256": cloud.digest(engine / "uv.lock"),
            "engine_files": {
                str(path.relative_to(engine)): cloud.digest(path)
                for path in sorted((engine / "rc_engine").rglob("*"))
                if path.is_file() and "__pycache__" not in path.parts
            },
            "resources": {
                "cpu": 3,
                "memory_mib": 6144,
                "max_containers": args.workers,
                "timeout_s": TIMEOUT,
            },
        }
        args.out.mkdir(parents=True, exist_ok=False)
        cloud.write_json(args.out / "source.json", identity)
        image = audit_image(modal, engine, snapshot)
        app = modal.App("rc-expanded-native-audit-" + args.out.name)
        remote = app.function(
            image=image,
            cpu=(3, 3),
            memory=(6144, 6144),
            max_containers=args.workers,
            single_use_containers=True,
            scaledown_window=2,
            timeout=TIMEOUT,
            retries=0,
            include_source=False,
        )(run_audit)
        errors = []
        with modal.enable_output(), app.run(environment_name="main"):
            provenance["modal_image_id"] = image.object_id
            cloud.write_json(
                args.out / "launch.json",
                {
                    "app_id": app.app_id,
                    "inputs": inputs,
                    "prefix": args.prefix,
                    "provenance": provenance,
                },
            )

            def submit(receipt):
                stem = Path(receipt).stem
                handle = remote.spawn(receipt, args.prefix, provenance)
                cloud.write_json(
                    args.out / (stem + ".call.json"),
                    {"input_receipt": receipt, "call_id": handle.object_id},
                )
                result = handle.get()
                audit_text = result.pop("audit_json")
                record = result["receipt"]
                receipt_local = args.out / (stem + ".receipt.json")
                cloud.write_json(receipt_local, record)
                if cloud.digest(receipt_local) != Path(result["path"]).stem:
                    raise ValueError(
                        "Returned audit receipt differs from its content address"
                    )
                if audit_text is not None:
                    sidecar = args.out / (stem + ".audit.json")
                    sidecar.write_text(audit_text)
                    if (
                        record["status"] == "completed"
                        and cloud.digest(sidecar) != record["audit_sha256"]
                    ):
                        raise ValueError(
                            "Returned audit report differs from its archived digest"
                        )
                cloud.write_json(args.out / (stem + ".ready.json"), result)
                print(result["receipt"]["status"], result["path"], flush=True)
                return result

            with ThreadPoolExecutor(args.workers) as pool:
                futures = {pool.submit(submit, receipt): receipt for receipt in inputs}
                for future in as_completed(futures):
                    receipt = futures[future]
                    try:
                        result = future.result()
                        if result["receipt"]["status"] != "completed":
                            errors.append(
                                {"input": receipt, "audit_receipt": result["path"]}
                            )
                    except Exception as exc:  # noqa: BLE001 -- finish independent shards
                        errors.append({"input": receipt, "error": repr(exc)})
        cloud.write_json(args.out / "closed.json", {"settled": True, "errors": errors})
        if errors:
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--prefix", default="datasets/expanded-native/v2")
    launch(parser.parse_args())


if __name__ == "__main__":
    main()
