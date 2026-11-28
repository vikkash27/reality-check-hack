"""Compare the Run 88 release with the verified handoff export on the event pack."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from infra.modal.pilot import GPU, make_image, save
from tools.import_participant_pack import sha256

PACK_HASH = "8b4b75864a04e86225890f50a399d7ab43a73d20ade871b97818464fd34efeb0"
BASELINE = "0e7093872f5d566e50d3d9917dfa797b77c45910"
WEIGHT = "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060"
TASKS = "bolt_to_tray,bolt_and_nut_to_fixture"


def inventory(path):
    return {
        str(p.relative_to(path)): sha256(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


def run(args):
    if (
        sha256(args.pack) != PACK_HASH
        or sha256(args.weights / "calibration.npz") != WEIGHT
    ):
        raise ValueError("Unexpected pack or calibration")
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        with zipfile.ZipFile(args.pack) as z:
            z.extractall(stage)
        pack = stage / "reality-check-practice"
        pilot = stage / "pilot"
        pilot.mkdir()
        for name in ("engine", "checks", "runner"):
            shutil.move(pack / name, pilot / name)
        shutil.copyfile(ROOT / "infra/modal/worker.py", pilot / "worker.py")
        subprocess.run(
            [
                "uv",
                "export",
                "--project",
                str(pilot / "engine"),
                "--frozen",
                "--no-dev",
                "--no-emit-project",
                "--no-header",
                "--output-file",
                str(stage / "requirements.txt"),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        image_info = json.loads((pack / "runtime/release.json").read_text())["image"]
        digest = (
            image_info["repository"]
            + "@"
            + image_info["platform_digests"]["linux/amd64"]
        )
        with zipfile.ZipFile(args.evidence) as z:
            expected = {}
            for line in z.read("SHA256SUMS").decode().splitlines():
                wanted, name = line.split("  ", 1)
                content = z.read(name)
                if hashlib.sha256(content).hexdigest() != wanted:
                    raise ValueError(f"Handoff checksum mismatch for {name}")
                if name.startswith("local-candidate/"):
                    rel = name.removeprefix("local-candidate/")
                    expected[rel] = wanted
                    path = stage / "candidate" / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
        if inventory(stage / "candidate") != expected:
            raise ValueError("Candidate inventory mismatch")
        roles = {"baseline": BASELINE}
        if args.candidate_commit:
            full_sha = subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", args.candidate_commit], text=True
            ).strip()
            if full_sha != args.candidate_commit:
                raise ValueError("Pass the full immutable candidate commit")
            roles["candidate"] = full_sha
            shutil.rmtree(stage / "candidate")
        for role, revision in roles.items():
            archive = stage / (role + ".zip")
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(ROOT),
                    "archive",
                    "--format=zip",
                    "-o",
                    str(archive),
                    revision,
                ],
                check=True,
            )
            with zipfile.ZipFile(archive) as z:
                z.extractall(stage / role)
        os.environ["MODAL_PROFILE"] = "vikkash27"
        app = modal.App("rc-run88-gate-" + str(int(time.time())))
        with app.run(environment_name="main"):
            base = modal.Image.from_registry(
                digest, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
            )
            base.build(app)
            for role in (
                ("candidate",) if args.candidate_only else ("candidate", "baseline")
            ):
                build = stage / ("build-" + role)
                build.mkdir()
                for src, dest in [
                    (stage / role, "submission"),
                    (args.weights.resolve(), "weights"),
                    (pilot, "pilot"),
                    (stage / "requirements.txt", "requirements.txt"),
                ]:
                    (build / dest).symlink_to(src)
                inputs = {
                    "submission": inventory(stage / role),
                    "weights": inventory(args.weights),
                }
                provenance = args.output / (role + "-inputs.json")
                save(provenance, inputs)
                image = (
                    make_image(base, build)
                    .add_local_file(
                        Path(__file__).with_name("probe.py"), "/gate/probe.py"
                    )
                    .add_local_file(provenance, "/gate/inputs.json")
                )
                image.build(app)
                env = {
                    "MUJOCO_GL": "egl",
                    "PYOPENGL_PLATFORM": "egl",
                    "NVIDIA_DRIVER_CAPABILITIES": "all",
                    "__EGL_VENDOR_LIBRARY_FILENAMES": "/scratch/nvidia-egl.json",
                    "HF_HUB_OFFLINE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                sandbox = modal.Sandbox.create(
                    "/opt/venv/bin/python",
                    "-u",
                    "/gate/probe.py",
                    TASKS,
                    app=app,
                    image=image,
                    block_network=True,
                    gpu=GPU,
                    cpu=4,
                    memory=12288,
                    timeout=360,
                    env=env,
                )
                out = args.output / (role + ".json")
                record = {
                    "app_id": app.app_id,
                    "sandbox_id": sandbox.object_id,
                    "image": digest,
                    "pack": PACK_HASH,
                    "role": role,
                    "code": roles.get(role, "handoff/SHA256SUMS"),
                    "sandbox_cap_s": 360,
                    "start": time.time(),
                    "journals": [],
                }
                save(out, record)
                try:
                    for line in sandbox.stdout:
                        key, val = line.split(" ", 1)
                        if key == "journal":
                            record["journals"].append(json.loads(val))
                        else:
                            record[key] = json.loads(val)
                        save(out, record)
                        print(role, key, flush=True)
                    sandbox.wait(raise_on_termination=False)
                    record.update(exit=sandbox.returncode, stderr=sandbox.stderr.read())
                finally:
                    sandbox.terminate()
                    record["finished"] = time.time()
                    save(out, record)
                if record.get("exit") != 0:
                    raise RuntimeError(f"{role} failed. See {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "evidence", "weights", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--candidate-commit")
    parser.add_argument(
        "--candidate-only",
        action="store_true",
        help="Reuse an existing baseline result for these identical seeds",
    )
    run(parser.parse_args())
