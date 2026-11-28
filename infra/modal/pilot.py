"""One native public practice pilot. Run locally with the Modal Python client."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.make_smoke_weights import write_smoke_config
from tools.import_participant_pack import archive_members, sha256, verify_original_files, verify_tree

GPU = "RTX-PRO-6000"
CAP = 600
OWNER = "vikkash27"
SCAFFOLD = "5ce09465ea03ff63e1bbb6c5e1d580d0e5564f11"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def find_pinned_archive():
    """Browsers often suffix a replacement download with (1) or (2)."""
    config = json.loads((ROOT / "configs/participant_pack.json").read_text())
    filename = Path(config["archive_name"])
    matches = (Path.home() / "Downloads").glob(filename.stem + "*" + filename.suffix)
    return next((p for p in sorted(matches) if p.is_file() and sha256(p) == config["archive_sha256"]), None)


def stage(pack, archive, stage_dir):
    config = json.loads((ROOT / "configs/participant_pack.json").read_text())
    if sha256(archive) != config["archive_sha256"]:
        raise ValueError("Participant archive SHA-256 mismatch")
    if pack is not None:
        verify_tree(pack, config)
        verify_original_files(pack, archive, config)
    pilot = stage_dir / "pilot"
    # Use the archive's list to exclude local .venv, bytecode and added files.
    with zipfile.ZipFile(archive) as source:
        release = json.loads(source.read(config["archive_root"] + "/runtime/release.json"))
        for member, parts in archive_members(source, config["archive_root"]):
            if member.is_dir() or parts[0] not in {"engine", "checks", "runner"}:
                continue
            destination = pilot.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as incoming, destination.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
    submission = stage_dir / "submission"
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", SCAFFOLD, "manifest.json", "policy"], cwd=ROOT, text=True)
    for name in paths.splitlines():
        path = submission / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(["git", "show", f"{SCAFFOLD}:{name}"], cwd=ROOT))
    weights = write_smoke_config(stage_dir / "weights")
    # NamedTemporaryFile creates 0600. The policy runs as the unprivileged submission UID.
    weights.chmod(0o444)
    worker = pilot / "worker.py"
    shutil.copyfile(Path(__file__).with_name("worker.py"), worker)
    requirements = stage_dir / "requirements.txt"
    subprocess.run(["uv", "export", "--project", str(pilot / "engine"), "--frozen", "--no-dev",
                    "--no-emit-project", "--no-header", "--output-file", str(requirements)],
                   check=True, stdout=subprocess.DEVNULL)
    image = release["image"]
    return {
        "pack_published_from": config["published_from"], "pack_archive_sha256": config["archive_sha256"],
        "policy_commit": SCAFFOLD, "hold_config_sha256": sha256(weights),
        "worker_sha256": sha256(worker), "launcher_sha256": sha256(Path(__file__)),
        "engine_requirements_sha256": sha256(requirements), "release": release["release_id"],
        "v13_image": image["repository"] + "@" + image["platform_digests"]["linux/amd64"],
        "v13_config_digest": image["config_digests"]["linux/amd64"],
    }


def make_image(base, stage_dir):
    # Keep the image's /opt/venv intact. Only the engine sees the locked engine dependencies.
    return (base.add_local_file(stage_dir / "requirements.txt", "/opt/engine-requirements.txt", copy=True)
            .run_commands("mkdir -p /scratch/tmp /scratch/home",
                          "python -m pip install --disable-pip-version-check --require-hashes --no-deps "
                          "--target /opt/engine-deps -r /opt/engine-requirements.txt")
            .add_local_dir(stage_dir / "pilot", "/pilot")
            .add_local_dir(stage_dir / "submission", "/submission")
            .add_local_dir(stage_dir / "weights", "/weights"))


def launch(stage_dir, output, record):
    import modal
    # Use the same interpreter as the actual launcher to verify the authenticated profile.
    profiles = json.loads(subprocess.check_output(
        [sys.executable, "-m", "modal", "profile", "list", "--json"], text=True))
    if not any(row["active"] and row["workspace"] == OWNER for row in profiles):
        raise ValueError(f"Select the configured {OWNER} Modal workspace")
    record["modal_client"] = modal.__version__
    app = modal.App(record["run_id"])
    with modal.enable_output(), app.run(environment_name="main"):
        record["app_id"] = app.app_id
        base = modal.Image.from_registry(record["v13_image"], setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
        mode = "practice" if record["requested_gpu"] else "cpu-practice"
        try:
            base.build(app)
        except Exception as exc:
            record["pinned_build_error"] = f"{type(exc).__name__}: {exc}"
            save(output / "launch.json", record)
            if not record["requested_gpu"]:
                raise
            mode = "engine-probe"
            base = modal.Image.debian_slim(python_version="3.12").apt_install("libegl1", "libgl1", "libglx0")
        if mode == "cpu-practice":
            base = base.apt_install("libosmesa6")
        image = make_image(base, stage_dir)
        image.build(app)
        record.update(mode=mode, modal_image_id=image.object_id)
        save(output / "launch.json", record)
        started = time.monotonic()
        render_env = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"} if mode == "cpu-practice" else {
            "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all",
            "__EGL_VENDOR_LIBRARY_FILENAMES": "/scratch/nvidia-egl.json",
        }
        sandbox = modal.Sandbox.create(
            "python", "-u", "/pilot/worker.py", mode, app=app, image=image, gpu=record["requested_gpu"],
            name=record["run_id"], timeout=CAP, cpu=4, memory=12288, block_network=True, env=render_env)
        record["sandbox_id"] = sandbox.object_id
        save(output / "launch.json", record)
        try:
            with (output / "stdout.txt").open("w") as log:
                for line in sandbox.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    if line.startswith("RESULT "):
                        save(output / "result.json", json.loads(line.removeprefix("RESULT ")))
            sandbox.wait(raise_on_termination=False)
            (output / "stderr.txt").write_text(sandbox.stderr.read())
            record["exit_code"] = sandbox.returncode
        finally:
            sandbox.terminate()
            record["client_create_to_cleanup_s"] = round(time.monotonic() - started, 3)
            save(output / "launch.json", record)
    return record["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, help="Optional unpacked tree to verify against the archive")
    parser.add_argument("--archive", type=Path, help="Exact supplied ZIP; defaults to the matching download")
    parser.add_argument("--output-root", type=Path, default=ROOT / ".local/modal-pilots")
    parser.add_argument("--cpu", action="store_true", help="Run corrected plumbing with software rendering and no GPU")
    args = parser.parse_args()
    args.archive = args.archive or find_pinned_archive()
    if args.archive is None:
        parser.error("Supply the current participant ZIP with --archive")
    if os.environ.get("MODAL_TOKEN_ID") or os.environ.get("MODAL_TOKEN_SECRET"):
        raise ValueError("Use configured profile authentication for workspace verification")
    os.environ["MODAL_PROFILE"] = OWNER
    now = datetime.now(timezone.utc)
    run_id = "rc-pilot-" + now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    output = args.output_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    print(f"Evidence: {output}", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        stage_dir = Path(directory)
        record = stage(args.pack, args.archive, stage_dir)
        record.update(run_id=run_id, requested_gpu=None if args.cpu else GPU, sandbox_timeout_s=CAP, workspace=OWNER,
                      created_utc=now.isoformat())
        save(output / "launch.json", record)
        try:
            return launch(stage_dir, output, record)
        except BaseException as exc:
            record["launcher_error"] = f"{type(exc).__name__}: {exc}"
            save(output / "launch.json", record)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
