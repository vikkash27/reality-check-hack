"""Dispatch independent CPU practice episodes using the frozen, private evaluator suite."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

from evaluation.transfer_scorecard.worker import fingerprint

HERE = Path(__file__).resolve().parent
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
ROOMS = {"office", "workshop", "industrial_bay", "real_cell"}
MEMORY_MIB = 4096
TIMEOUT_SECONDS = 1500


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def inventory(root):
    return {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in sorted(root.rglob("*")) if path.is_file() and "__pycache__" not in path.parts
    }


def stage_policy(repo, revision, workspace):
    stage = workspace / "participant"
    stage.mkdir()
    archive = workspace / "participant.zip"
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--verify",
                                      "--end-of-options", f"{revision}^{{commit}}"], text=True).strip()
    if commit != revision:
        raise ValueError("Pass the full policy commit.")
    subprocess.run(["git", "-C", str(repo), "archive", "--format=zip",
                    "--output", str(archive), commit], check=True)
    with zipfile.ZipFile(archive) as exports:
        exports.extractall(stage)
    return stage


def read_suite(path):
    suite = json.loads(path.read_text())
    definitions = {row["task_id"]: row for row in suite["held_out_definitions"]}
    if (suite["schema"] != 1 or suite["split"] != "evaluation_only" or len(definitions) != 4
            or {row.get("wire_id") for row in definitions.values()} != {"1", "2", "3", "4"}
            or any(row.get("visibility") != "hidden" for row in definitions.values())):
        raise ValueError("Expected four anonymous, evaluator-only task definitions.")
    tasks = set(PUBLIC) | definitions.keys()
    rows = suite["cases"]
    if (len(rows) != 24 or len({row["seed"] for row in rows}) != 24
            or {row["task"] for row in rows} != tasks):
        raise ValueError("Expected six families and 24 distinct seeds.")
    for task in tasks:
        group = [row for row in rows if row["task"] == task]
        segment, weight = ("public", 1.0) if task in PUBLIC else ("held_out", 1.5)
        if (len(group) != 4 or {row["repetition"] for row in group} != {1, 2, 3, 4}
                or {row["room"] for row in group} != ROOMS
                or any(row["segment"] != segment or row["weight"] != weight for row in group)):
            raise ValueError(f"Wrong balance for {task}.")
    if (suite["max_steps"], suite["act_budget_s"], suite["camera_configuration"], suite["scoring_safety"]) != (
            1200, 60, "three_view", "measure"):
        raise ValueError("The scored suite uses the frozen 1,200-step and 60-second public practice protocol.")
    protocol = {key: suite[key] for key in ("max_steps", "act_budget_s", "camera_configuration",
                                            "profile", "scoring_safety", "pack")}
    return suite, definitions, protocol


def execute(case, definition, protocol, input_hashes, volume):
    import hashlib
    import sys
    sys.path.insert(0, "/scorecard")
    from transfer_worker import run_case
    from pathlib import Path

    for root, wanted in input_hashes.items():
        folder = Path(root)
        actual = {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sorted(folder.rglob("*")) if path.is_file() and "__pycache__" not in path.parts}
        if actual != wanted:
            raise ValueError(f"Staged bytes differ for {root}")
    result = run_case(case, definition, Path("/pack"), Path("/participant"), Path("/weights"), protocol)
    relative = f"{case['ordinal']:02}"
    destination = Path("/capture") / relative
    destination.mkdir(mode=0o700)
    journal = result.pop("journal_gz")
    (destination / "episode.jsonl.gz").write_bytes(journal)
    (destination / "result.json").write_text(json.dumps(result, allow_nan=False))
    volume.commit()
    return relative


def transport_probe(volume):
    from pathlib import Path
    path = Path("/capture/.readback-check")
    path.write_bytes(b"rc-scorecard-private-volume")
    volume.commit()


def save_case(directory, case, bundle):
    ordinal = case["ordinal"]
    blob = bundle.pop("journal_gz")
    if hashlib.sha256(blob).hexdigest() != bundle["journal_sha256"]:
        raise ValueError(f"Journal transport checksum mismatch for repetition {ordinal}")
    (directory / "journals" / f"episode-{ordinal}.jsonl.gz").write_bytes(blob)
    path = directory / "cases" / f"{ordinal:02}.json"
    write_json(path, bundle)
    return path


def download_case(volume, prefix, directory, case):
    remote = f"{prefix}/{case['ordinal']:02}"
    bundle = json.loads(b"".join(volume.read_file(f"{remote}/result.json")))
    bundle["journal_gz"] = b"".join(volume.read_file(f"{remote}/episode.jsonl.gz"))
    return save_case(directory, case, bundle), bundle["row"]


def launch(args):
    import modal
    import sys

    if sys.version_info[:2] != (3, 11):
        raise ValueError("Run the Modal launcher with Python 3.11, matching the worker image.")
    suite, definitions, protocol = read_suite(args.suite)
    if file_hash(args.archive) != suite["pack_zip_sha256"]:
        raise ValueError("Participant ZIP changed.")
    model_files = inventory(args.weights)
    if set(model_files) != {".gitattributes", "ATTRIBUTION.md", "README.md", "calibration.npz", "config.json"}:
        raise ValueError("Expected the five pinned calibration snapshot files.")
    weights_sha = suite["weights_sha"]
    if args.provenance_revisions:
        revision = args.provenance_revisions
    else:
        revision = suite["policy_sha"]
    archive_output = args.output
    archive_output.mkdir(parents=True, exist_ok=False)
    (archive_output / "cases").mkdir()
    (archive_output / "journals").mkdir()
    selected = [
        {**case, "ordinal": n} for n, case in enumerate(suite["cases"], 1)
        if not args.case or n in args.case
    ]
    if not selected:
        raise ValueError("No cases selected.")
    token = f"rc-local-transfer-{archive_output.name}"
    prefix = f"scorecards/{suite['id']}/{archive_output.name}-{time.time_ns()}"
    with tempfile.TemporaryDirectory(prefix="rc-scorecard-build-") as temporary:
        root = Path(temporary)
        pack = root / "reality-check-practice"
        with zipfile.ZipFile(args.archive) as archive:
            for name in archive.namelist():
                rel = Path(name).parts[1:]
                if rel and rel[0] in {"engine", "runner", "checks", "starter", "PUBLISHED_FROM"}:
                    archive.extract(name, root)
        if (pack / "PUBLISHED_FROM").read_text().strip() != suite["pack"]:
            raise ValueError("Participant pack revision changed.")
        stage = stage_policy(args.repo, revision, root)
        input_hashes = {"/participant": inventory(stage), "/weights": model_files}
        provenance = {
            "suite_sha256": file_hash(args.suite), "suite_id": suite["id"],
            "policy_sha": revision, "policy_tree_sha256": fingerprint(input_hashes["/participant"]),
            "weights_repo": suite["weights_repo"], "weights_sha": weights_sha, "weights_files": model_files,
            "pack": suite["pack"], "pack_zip_sha256": suite["pack_zip_sha256"], "images_every": 48,
            "worker_sha256": file_hash(HERE / "worker.py"), "cpu": args.cpus, "gpu": None, "memory_mib": MEMORY_MIB,
            "volume": args.volume, "volume_prefix": prefix,
            "max_containers": args.parallel, "sandbox_timeout_s": TIMEOUT_SECONDS,
            "case_ordinals": [case["ordinal"] for case in selected], "protocol": protocol,
            "scheduled_at": time.time(), "failures": {},
        }
        out_launch = archive_output / "launch.json"
        write_json(out_launch, provenance)
        image = (
            modal.Image.debian_slim(python_version="3.11")
            .apt_install("git", "zstd", "libosmesa6", "libgl1", "libglib2.0-0")
            .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "opencv-python-headless==4.13.0.92")
            .pip_install("httpx==0.28.1", "huggingface_hub==1.33.0")
            .env({
                "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "GALLIUM_DRIVER": "llvmpipe",
                "LP_NUM_THREADS": str(args.cpus), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1", "RC_SAFETY_STOP": "measure",
            })
            .add_local_dir(pack, "/pack", ignore=["**/__pycache__/**"])
            .add_local_dir(stage, "/participant", ignore=[])
            .add_local_dir(args.weights, "/weights", ignore=[])
            .add_local_file(HERE / "worker.py", "/scorecard/transfer_worker.py")
        )
        volume = modal.Volume.from_name(args.volume, environment_name=args.environment, create_if_missing=True, version=2)
        mount = volume.with_mount_options(sub_path="/" + prefix)
        app = modal.App(token, include_source=False)
        remote = app.function(
            image=image, serialized=True, volumes={"/capture": mount},
            cpu=(args.cpus, args.cpus), memory=(MEMORY_MIB, MEMORY_MIB),
            max_containers=args.parallel, single_use_containers=True, timeout=TIMEOUT_SECONDS,
            retries=0, block_network=True,
        )(execute)
        probe = app.function(image=image, serialized=True, volumes={"/capture": mount}, cpu=0.25,
                             memory=256, timeout=30, single_use_containers=True, block_network=True)(transport_probe)
        with modal.enable_output(), app.run(environment_name=args.environment):
            provenance.update(app_id=app.app_id, image_id=image.object_id, function_id=remote.object_id)
            write_json(out_launch, provenance)
            probe.remote(mount)
            if b"".join(volume.read_file(f"{prefix}/.readback-check")) != b"rc-scorecard-private-volume":
                raise RuntimeError("Private volume transport readback differs.")
            provenance["dispatched_at"] = time.time()
            calls = {}
            for case in selected:
                handle = remote.spawn(case, definitions.get(case["task"]), protocol, input_hashes, mount)
                calls[case["ordinal"]] = handle, case
            provenance["calls"] = {n: handle.object_id for n, (handle, _) in calls.items()}
            write_json(out_launch, provenance)
            print(f"{app.app_id}: scheduled {len(calls)} independent CPU repetitions", flush=True)
            def download(handle, case):
                if handle.get() != f"{case['ordinal']:02}":
                    raise ValueError("Volume receipt has the wrong ordinal.")
                return download_case(volume, prefix, archive_output, case)

            with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                waiting = {pool.submit(download, handle, case): case for handle, case in calls.values()}
                for future in as_completed(waiting):
                    case = waiting[future]
                    try:
                        destination, row = future.result()
                        print(f"Scored {case['ordinal']:02} {case['task']} {row['steps']} steps "
                              f"{row['score']} points → {destination.name}", flush=True)
                    except Exception as exc:
                        provenance["failures"][case["ordinal"]] = str(exc)
                        print(f"Case {case['ordinal']:02} failed: {exc}", flush=True)
                        write_json(out_launch, provenance)
        provenance["finished_at"] = time.time()
        write_json(out_launch, provenance)
        return int(bool(provenance["failures"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("suite", "archive", "repo", "weights", "output"):
        parser.add_argument(f"--{name}", type=lambda v: Path(v).expanduser().resolve(), required=True)
    parser.add_argument("--parallel", type=int, default=24, choices=range(1, 25), metavar="1–24")
    parser.add_argument("--cpus", type=int, default=3, choices=(2, 3, 4))
    parser.add_argument("--volume", default="rc-local-transfer-eval", help="Private v2 Modal replay volume")
    parser.add_argument("--case", action="append", type=int, choices=range(1, 25), metavar="ORDINAL")
    parser.add_argument("--environment", default="main")
    parser.add_argument("--provenance-revisions", help="Optional full code SHA for a separately labelled challenger.")
    args = parser.parse_args(argv)
    return launch(args)


if __name__ == "__main__":
    raise SystemExit(main())
