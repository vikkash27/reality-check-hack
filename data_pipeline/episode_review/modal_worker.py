"""One-shot private CPU recording and review of team-owned expanded-native shards."""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STORE = Path("/volume")
PREFIX = "datasets/episode-review/v1"
VOLUME = "reality-check-flux3-pilot"
WORKSPACE = "vikkash27"
ENVIRONMENT = "main"
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
DIGEST = r"[a-f0-9]{64}"
PRODUCER_RECEIPT = (
    rf"datasets/expanded-native/[a-zA-Z0-9][\w.-]*/receipts/{DIGEST}\.json"
)
PRODUCER_FILES = [
    "configs/evaluation.json",
    "data_pipeline/expanded_native/collect.py",
    "data_pipeline/expanded_native/mixed.py",
    "data_pipeline/public_curriculum/collect.py",
    "data_pipeline/public_curriculum/protocol.py",
    "data_pipeline/command_labels.py",
    "data_pipeline/sim/engine.py",
    "data_pipeline/sim/replay.py",
    "data_pipeline/sim/seeds.py",
    "data_pipeline/sim/fixture_bolt_teacher.py",
    "data_pipeline/sim/nut_teacher.py",
    "data_pipeline/sim/teacher.py",
    "training/flux_goals.py",
    "training/playground_fit_data.py",
    "training/transfer_fit_data.py",
    "training/modal_pilot.py",
    "training/flux_pilot_step.py",
]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def stage(source, dest, relative):
    path = dest / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, path)
    return sha(path)


def import_archive(receipt_path, raw):
    """Admit only a producer-completed, content-addressed practice shard."""
    if not re.fullmatch(PRODUCER_RECEIPT, receipt_path):
        raise ValueError("Expected an immutable expanded-native practice receipt")
    source = STORE / receipt_path
    if sha(source) != source.stem:
        raise ValueError("Producer receipt checksum mismatch")
    record = json.loads(source.read_bytes())
    archive = record["archive"]
    expected = f"{source.parent.parent}/shards/{archive['sha256']}.tar.gz"
    path = STORE / archive["path"]
    if (
        record["status"] != "completed"
        or record["job"]["family"] not in {"mixed", "nut", "assembly"}
        or record["provenance"]["pack"] != PACK
        or not re.fullmatch(DIGEST, archive["sha256"])
        or str(path) != expected
        or sha(path) != archive["sha256"]
    ):
        raise ValueError("Unexpected producer, archive path, status or digest")
    raw.mkdir()
    with tarfile.open(path) as tar:
        for member in tar:
            name = Path(member.name)
            if name.parts[:2] != ("episodes", "data"):
                continue
            suffix = name.relative_to("episodes/data")
            if ".." in suffix.parts or not (member.isdir() or member.isfile()):
                raise ValueError("Unexpected archive member")
            target = raw / suffix
            if member.isdir():
                target.mkdir(exist_ok=True, parents=True)
            else:
                target.parent.mkdir(exist_ok=True, parents=True)
                with tar.extractfile(member) as stream, target.open("xb") as out:
                    shutil.copyfileobj(stream, out)
    if sha(raw / "manifest.json") != record["dataset"]["manifest_sha256"]:
        raise ValueError("Expanded-native manifest checksum mismatch")


def run_json(command):
    result = subprocess.run(
        command, cwd="/src", text=True, stdout=subprocess.PIPE, check=True
    )
    return json.loads(result.stdout)


def release_members(manifest, queue, revision):
    payload = (
        json.dumps(
            {"manifest": manifest, "queue": queue},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    if (
        hashlib.sha256(payload).hexdigest() != revision
        or manifest["source"]["family"] != "reviewed_native_practice"
    ):
        raise ValueError("Reviewed export content address mismatch")
    members = {}
    parents = manifest["source"]["episodes"]
    for row in manifest["windows"]:
        name, parent = row["file"], row["parent"]
        ep = parents[parent]
        if (
            not re.fullmatch(DIGEST + r"-[0-9]+\.npz", name)
            or name in members
            or not name.startswith(parent + "-")
            or row["split"] != "train"
            or row["catalog_split"] != "development"
            or row["panel"] != "expanded_native_train"
            or not ep["replayed"]
            or not ep["physical"]["accepted"]
            or not re.fullmatch(DIGEST, row["sha256"])
            or {history["gate"] for history in ep["review_history"]} != {"imitation"}
        ):
            raise ValueError("Invalid reviewed training window")
        members[name] = row["sha256"]
    return members


def prepare_release(receipt_path, archive):
    receipt = json.loads(receipt_path.read_bytes())
    directory = Path(receipt["dataset"]).resolve(strict=True)
    manifest = json.loads((directory / "manifest.json").read_bytes())
    queue = json.loads((directory / "recovery-review.json").read_bytes())
    members = release_members(manifest, queue, directory.name)
    if (
        len(members) != receipt["windows"]
        or len(queue) != receipt["review_or_recovery_episodes"]
        or len(manifest["source"]["episodes"]) != receipt["imitation_episodes"]
    ):
        raise ValueError("Learner receipt counts differ from materialised release")
    for name in ("manifest.json", "recovery-review.json"):
        members[name] = sha(directory / name)
    with tarfile.open(archive, "w") as tar:
        for name, expected in sorted(members.items()):
            path = directory / name
            if path.is_symlink() or sha(path) != expected:
                raise ValueError(f"Changed materialised learner file {name}")
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            with path.open("rb") as stream:
                tar.addfile(info, stream)
    return {
        "revision": directory.name,
        "archive_sha256": sha(archive),
        "files": len(members),
        "manifest_sha256": members["manifest.json"],
        "recovery_sha256": members["recovery-review.json"],
        "counts": {k: v for k, v in receipt.items() if k != "dataset"},
    }


def publish_release(job, volume):
    relative = f"{PREFIX}/learner-releases/{job['revision']}"
    dest = STORE / relative
    archive = Path("/input/release.tar")
    if sha(archive) != job["archive_sha256"]:
        raise ValueError("Learner transfer archive checksum mismatch")
    with tarfile.open(archive) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))
        queue = json.load(tar.extractfile("recovery-review.json"))
        members = release_members(manifest, queue, job["revision"])
        members.update(
            {
                "manifest.json": job["manifest_sha256"],
                "recovery-review.json": job["recovery_sha256"],
            }
        )
        if len(members) != job["files"] or set(tar.getnames()) != set(members):
            raise ValueError("Learner transfer membership mismatch")
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                stage_dir = Path(temp) / "dataset"
                stage_dir.mkdir()
                for name, expected in members.items():
                    info = tar.getmember(name)
                    if not info.isfile():
                        raise ValueError("Unexpected learner archive entry")
                    path = stage_dir / name
                    with tar.extractfile(info) as source, path.open("xb") as target:
                        shutil.copyfileobj(source, target)
                    if sha(path) != expected:
                        raise ValueError(f"Incorrect extracted bytes for {name}")
                try:
                    stage_dir.rename(dest)
                except OSError:
                    if not dest.is_dir():
                        raise
    volume.commit()
    volume.reload()
    if {f.name for f in dest.iterdir()} != set(members):
        raise ValueError("Unpacked directory membership mismatch")
    for name, expected in members.items():
        if sha(dest / name) != expected:
            raise ValueError(f"Durable volume readback differs for {name}")
    return {
        "job": job,
        "volume": VOLUME,
        "environment": ENVIRONMENT,
        "volume_path": relative,
        "verified_files": len(members),
        "dataset_bytes": sum((dest / n).stat().st_size for n in members),
        "source_hashes_matched_after_volume_reload": True,
    }


def worker(job):
    import modal

    volume = modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT)
    if job["mode"] == "publish-learner":
        return publish_release(job, volume)
    relative = f"{PREFIX}/attempts/{uuid.uuid4().hex}"
    folder = STORE / relative
    folder.mkdir(parents=True)
    if job["mode"] in ("record", "import"):
        raw = folder / "native"
        if job["mode"] == "record":
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "data_pipeline.expanded_native.collect",
                    "--out",
                    str(raw),
                    "--family",
                    "mixed",
                    "--seeds",
                    str(job["seed"]),
                ],
                check=True,
                cwd="/src",
            )
        else:
            import_archive(job["producer_receipt"], raw)
        report = json.loads((raw / "report.json").read_bytes())
        if (
            not report["episodes"]
            or any(ep["split"] != "train" for ep in report["episodes"])
            or sha(raw / "manifest.json") != report["manifest_sha256"]
        ):
            raise ValueError("Expected complete native practice training shard")
        result = {
            "native_root": str(raw.relative_to(STORE)),
            "manifest_sha256": report["manifest_sha256"],
            "attempted": len(report["episodes"]),
            "accepted_by_producer": report["accepted"],
            "windows": report["windows"],
            "coverage": report["coverage"],
        }
        if job["mode"] == "record":
            frozen = folder / "producer-source"
            digests = {
                name: stage(Path("/src") / name, frozen, name)
                for name in PRODUCER_FILES
            }
            (frozen / "source.json").write_text(json.dumps(digests, sort_keys=True))
            result["producer_source"] = str(frozen.relative_to(STORE))
            result["producer_source_sha256"] = identity(digests)
    elif job["mode"] == "failure-media":
        manifest = STORE / job["manifest"]
        if sha(manifest) != manifest.parent.name:
            raise ValueError("Reviewed practice manifest digest mismatch")
        command = [
            sys.executable,
            "-m",
            "data_pipeline.episode_review.failure_replay",
            "--manifest",
            str(manifest),
            "--episode",
            job["episode"],
            "--out",
            str(folder / "media"),
            "--engine-dir",
            "/pack/engine",
        ]
        clip = run_json(command)
        if clip != run_json(command):
            raise ValueError("Failure MP4 retry differed")
        metadata = Path(clip["metadata"])
        attest = Path(
            json.loads(metadata.read_bytes())["replay_media"]["attestation"]["file"]
        )
        witness = json.loads(attest.read_bytes())
        result = {
            "clip": clip,
            "mp4_path": str(Path(clip["path"]).relative_to(STORE.resolve())),
            "metadata_path": str(metadata.relative_to(STORE.resolve())),
            "metadata_sha256": sha(metadata),
            "replay_path": str(attest.relative_to(STORE.resolve())),
            "replay_sha256": sha(attest),
            "matched_steps": witness["matched_state_hashes"],
            "camera_samples": len(witness["frames"]),
            "producer_sha256": witness["producer_sha256"],
            "retry_identical": True,
        }
    else:
        out = folder / "review"
        reports = []
        for capture in job["captures"]:
            raw = STORE / capture["native_root"]
            if sha(raw / "manifest.json") != capture["manifest_sha256"]:
                raise ValueError("Capture manifest changed")
            command = [
                sys.executable,
                "-m",
                "data_pipeline.episode_review",
                "--native-root",
                str(raw),
                "--out",
                str(out),
            ]
            first = run_json(command)
            if (
                first != run_json(command)
                or first["round_trip"]["matched"] != first["episodes"]
            ):
                raise ValueError("Repeated intake or private review round trip differs")
            reports.append(
                dict(
                    first,
                    manifest_path=str(
                        Path(first["manifest"]).relative_to(STORE.resolve())
                    ),
                    feedback_path=str(
                        Path(first["feedback"]).relative_to(STORE.resolve())
                    ),
                )
            )
        command = [
            sys.executable,
            "-m",
            "data_pipeline.episode_review.learner",
            "--store",
            str(out),
            "--out",
            str(folder / "learner"),
        ]
        learner = run_json(command)
        if learner != run_json(command):
            raise ValueError("Learner materialisation differed on retry")
        dataset = Path(learner["dataset"])
        result = {
            "review_root": str(out.relative_to(STORE)),
            "batches": reports,
            "admission_retry_identical": True,
            "learner": dict(
                learner,
                volume_path=str(dataset.relative_to(STORE.resolve())),
                manifest_sha256=sha(dataset / "manifest.json"),
                recovery_sha256=sha(dataset / "recovery-review.json"),
                retry_identical=True,
            ),
        }
    result.update(
        job=job,
        volume=VOLUME,
        environment=ENVIRONMENT,
        function_call_id=modal.current_function_call_id(),
    )
    volume.commit()
    return result


def read_pointer(volume, key):
    try:
        return json.loads(b"".join(volume.read_file(key)))
    except FileNotFoundError:
        return None


def publish_audit(volume, store, release_receipt):
    """Publish the selected native review revisions independently of learner data."""
    from data_pipeline.episode_review.store import digest, read, reconcile

    release = read(release_receipt)
    dataset = Path(release["dataset"])
    if not re.fullmatch(DIGEST, dataset.name):
        raise ValueError("Expected an immutable learner dataset revision")
    members = {}
    batches = []
    for pointer in sorted(store.glob("batches/*/receipt.json")):
        base = pointer.parent
        receipt = read(pointer)
        manifest = read(base / "manifest.json")
        review_dir = base / "reviews" / receipt["review_revision"]
        if not re.fullmatch(DIGEST, review_dir.name) or not re.fullmatch(
            DIGEST, base.name
        ):
            raise ValueError("Invalid review pointer")
        review = read(review_dir / "review.json")
        feedback = reconcile(manifest, review)
        if (
            digest(manifest) != base.name
            or digest(review) != review_dir.name
            or receipt["round_trip"]["feedback_sha256"] != digest(feedback)
            or feedback != read(review_dir / "feedback.json")
            or receipt != read(review_dir / "receipt.json")
        ):
            raise ValueError("Audit digest mismatch")
        for row in manifest["episodes"]:
            if row["gate"] == "excluded":
                if (
                    row.get("action_hash")
                    or row.get("source", {}).get("windows")
                    or row.get("source", {}).get("trajectory")
                    or "cameras" in row
                    or "evidence" in row
                ):
                    raise ValueError(
                        "Outside-practice evidence must be identifier-only"
                    )
            elif row["split"] not in {"train", "dev", "development"}:
                raise ValueError("Unexpected split in private practice audit")
        for path in (
            base / "manifest.json",
            pointer,
            review_dir / "review.json",
            review_dir / "feedback.json",
            review_dir / "receipt.json",
        ):
            members[str(path.relative_to(store))] = sha(path)
        batches.append(
            {
                "batch_id": base.name,
                "review_revision": review_dir.name,
                "manifest": str((base / "manifest.json").relative_to(store)),
                "feedback": str((review_dir / "feedback.json").relative_to(store)),
                "receipt": str(pointer.relative_to(store)),
                "counts": receipt["counts"],
            }
        )
    if not batches:
        raise ValueError("No complete review batches")
    index = {
        "dataset_revision": dataset.name,
        "dataset_manifest_sha256": sha(dataset / "manifest.json"),
        "recovery_queue_sha256": sha(dataset / "recovery-review.json"),
        "batches": batches,
        "files": members,
    }
    payload = json.dumps(index, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    checksum = hashlib.sha256(payload).hexdigest()
    dest = f"{PREFIX}/learner-audits/{dataset.name}/{checksum}"
    try:
        with volume.batch_upload() as upload:
            for name in members:
                upload.put_file(store / name, f"{dest}/{name}")
            upload.put_file(io.BytesIO(payload), f"{dest}/index.json")
    except FileExistsError:
        pass
    for name, expected in {**members, "index.json": checksum}.items():
        check = hashlib.sha256()
        for block in volume.read_file(f"{dest}/{name}"):
            check.update(block)
        if check.hexdigest() != expected:
            raise ValueError("Review audit readback mismatch")
    print(
        json.dumps(
            {
                "volume": VOLUME,
                "environment": ENVIRONMENT,
                "volume_path": dest,
                "index": dest + "/index.json",
                "index_sha256": checksum,
                "files_read_back": len(members) + 1,
                "batches": len(batches),
                "learner_revision": dataset.name,
            }
        )
    )


def run(args):
    import modal

    profiles = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "modal", "profile", "list", "--json"]
        )
    )
    if not any(row["active"] and row["workspace"] == WORKSPACE for row in profiles):
        raise ValueError("Select the vikkash27 Modal team workspace")
    volume = modal.Volume.from_name(
        VOLUME, environment_name=ENVIRONMENT, create_if_missing=False
    )
    volume.hydrate()
    if args.mode == "publish-audit":
        publish_audit(volume, args.store, args.receipt)
        return
    job = {"mode": args.mode}
    with tempfile.TemporaryDirectory() as temp:
        src = Path(temp) / "src"
        source = {}

        def add(base, name):
            source[name] = stage(base / name, src, name)

        add(ROOT, "data_pipeline/episode_review/modal_worker.py")
        image = modal.Image.debian_slim(python_version="3.11")
        if args.mode in ("record", "failure-media"):
            engine = args.engine_dir.resolve()
            pack = engine.parent / "PUBLISHED_FROM"
            if pack.read_text().strip() != PACK:
                raise ValueError("Expected the pinned native practice engine")
            revision_arg = getattr(args, "producer_revision", None)
            if revision_arg and not re.fullmatch(r"[0-9a-f]{40}", revision_arg):
                raise ValueError("Expected an immutable producer commit")
            for name in PRODUCER_FILES:
                if revision_arg:
                    path = src / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(
                        subprocess.check_output(
                            ["git", "show", f"{revision_arg}:{name}"],
                            cwd=args.producer_root,
                        )
                    )
                    source[name] = sha(path)
                else:
                    add(args.producer_root, name)
            pack_stage = Path(temp) / "pack"
            for path in [
                pack,
                *(
                    engine / name
                    for name in (
                        "pyproject.toml",
                        "uv.lock",
                        ".python-version",
                        "docker-entrypoint.sh",
                    )
                ),
                *sorted((engine / "rc_engine").rglob("*")),
            ]:
                if path.is_file() and "__pycache__" not in path.parts:
                    relative = str(path.relative_to(engine.parent))
                    source["pack/" + relative] = stage(path, pack_stage, relative)
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=args.producer_root, text=True
            ).strip()
            revision = revision_arg or revision
            job.update(pack=PACK, producer_revision=revision)
            if args.mode == "failure-media":
                if not re.fullmatch(
                    PREFIX
                    + rf"/attempts/[a-f0-9]{{32}}/review/batches/{DIGEST}/manifest.json",
                    args.manifest,
                ) or not re.fullmatch(DIGEST, args.episode):
                    raise ValueError(
                        "Expected a private review manifest and episode digest"
                    )
                for name in ["failure_replay", "media", "native", "store"]:
                    add(ROOT, f"data_pipeline/episode_review/{name}.py")
                job.update(manifest=args.manifest, episode=args.episode)
            else:
                job["seed"] = args.seed
            image = (
                image.apt_install(
                    "git",
                    "libosmesa6",
                    "libegl1",
                    "libgl1",
                    "libgl1-mesa-dri",
                    "libglib2.0-0",
                    *(
                        ["ffmpeg", "fonts-dejavu-core"]
                        if args.mode == "failure-media"
                        else []
                    ),
                )
                .pip_install(
                    "mujoco==4.0.1",
                    "numpy==2.4.6",
                    "pillow==13.0.0",
                    "opencv-python-headless==4.13.0.92",
                )
                .env(
                    {
                        "RC_ENGINE_DIR": "/pack/engine",
                        "MUJOCO_GL": "osmesa",
                        "PYOPENGL_PLATFORM": "osmesa",
                        "RC_SAFETY_STOP": "enforce",
                        "LP_NUM_THREADS": "2",
                        "OPENBLAS_NUM_THREADS": "1",
                        "PYTHONPATH": "/src",
                        "EXPANDED_NATIVE_CODE_REVISION": revision,
                    }
                )
                .add_local_dir(pack_stage, "/pack")
            )
        elif args.mode == "publish-learner":
            archive = Path(temp) / "release.tar"
            job.update(prepare_release(args.receipt, archive))
            image = image.env({"PYTHONPATH": "/src"}).add_local_file(
                archive, "/input/release.tar"
            )
        elif args.mode == "import":
            if not re.fullmatch(PRODUCER_RECEIPT, args.producer_receipt):
                raise ValueError(
                    "Expected an expanded-native content-addressed receipt"
                )
            job.update(producer_receipt=args.producer_receipt)
            image = image.env({"PYTHONPATH": "/src"})
        else:
            job["captures"] = []
            for key in sorted(set(args.capture_key)):
                if not re.fullmatch(DIGEST, key):
                    raise ValueError("Expected a capture key from record or import")
                capture = read_pointer(volume, f"{PREFIX}/captures/{key}.json")
                if not capture or not re.fullmatch(
                    PREFIX + r"/attempts/[a-f0-9]{32}/native", capture["native_root"]
                ):
                    raise ValueError("Unknown practice capture")
                job["captures"].append(
                    {
                        "key": key,
                        "native_root": capture["native_root"],
                        "manifest_sha256": capture["manifest_sha256"],
                    }
                )
            for name in ("__init__", "__main__", "native", "store", "learner"):
                add(ROOT, f"data_pipeline/episode_review/{name}.py")
            for name in PRODUCER_FILES:
                if name.startswith("training/") or name in {
                    "configs/evaluation.json",
                    "data_pipeline/sim/seeds.py",
                    "data_pipeline/command_labels.py",
                }:
                    add(ROOT, name)
            image = image.pip_install("numpy==2.4.6", "pillow==13.0.0").env(
                {"PYTHONPATH": "/src"}
            )
        job["source_sha256"] = identity(source)
        key = identity(job)
        kind = {
            "review": "reviews",
            "failure-media": "media",
            "publish-learner": "learner-receipts",
        }.get(args.mode, "captures")
        pointer = f"{PREFIX}/{kind}/{key}.json"
        result = read_pointer(volume, pointer)
        cached = result is not None
        if not cached:
            from data_pipeline.episode_review.modal_worker import (
                worker as remote_worker,
            )

            image = image.add_local_dir(src, "/src")
            app = modal.App("rc-private-episode-review")
            task = app.function(
                image=image,
                volumes={str(STORE): volume},
                include_source=False,
                timeout=900,
                cpu=(3, 3),
                memory=(6144, 6144),
                max_containers=1,
                block_network=True,
                retries=0,
            )(remote_worker)
            with app.run(environment_name=ENVIRONMENT):
                result = task.remote(job)
                result["image_id"] = image.object_id
            payload = json.dumps(result, sort_keys=True).encode()
            try:
                with volume.batch_upload() as upload:
                    upload.put_file(io.BytesIO(payload), pointer)
            except FileExistsError:
                pass
            result = read_pointer(volume, pointer)
        if not result or result["job"] != job:
            raise RuntimeError("Published job receipt does not match request")
        if args.mode == "publish-learner":
            for name, key_name in (
                ("manifest.json", "manifest_sha256"),
                ("recovery-review.json", "recovery_sha256"),
            ):
                check = hashlib.sha256()
                for block in volume.read_file(result["volume_path"] + "/" + name):
                    check.update(block)
                if check.hexdigest() != job[key_name]:
                    raise ValueError("Independent API readback differs for " + name)
        reply = dict(key=key, receipt_path=pointer, cache_hit=cached, **result)
        print(json.dumps(reply, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    record = commands.add_parser("record")
    record.add_argument("--producer-root", type=Path, required=True)
    record.add_argument(
        "--producer-revision", help="Immutable producer commit for recording"
    )
    record.add_argument("--engine-dir", type=Path, required=True)
    record.add_argument(
        "--seed",
        type=int,
        required=True,
        choices=range(21860400, 21860464),
        metavar="TRAIN_SEED",
    )
    failure = commands.add_parser("failure-media")
    failure.add_argument("--manifest", required=True)
    failure.add_argument("--episode", required=True)
    failure.add_argument("--producer-root", type=Path, required=True)
    failure.add_argument(
        "--producer-revision", help="Immutable producer commit for replay"
    )
    failure.add_argument("--engine-dir", type=Path, required=True)
    commands.add_parser("import").add_argument("--producer-receipt", required=True)
    audit = commands.add_parser("publish-audit")
    audit.add_argument("--store", type=Path, required=True)
    audit.add_argument("--receipt", type=Path, required=True)
    commands.add_parser("publish-learner").add_argument(
        "--receipt", required=True, type=Path
    )
    commands.add_parser("review").add_argument(
        "--capture-key", required=True, nargs="+"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
