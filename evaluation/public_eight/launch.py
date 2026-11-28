"""Launch a single prelocked arm/task shard in the offline AMD64 practice runtime."""

import argparse
import json
import shutil
import subprocess
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import modal

# Put a checkout of the pinned parity commit on PYTHONPATH.
from tools.candidate_parity.gate import build, digest, identity, inventory

from tools.import_participant_pack import archive_members

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = json.loads((HERE / "lock.json").read_text())
SNAPSHOT = "runs/act-flux-bolt/encoder-swap01/fit/step-08000"
REQUIRED = (
    "inventory.json",
    "export.json",
    "model.safetensors",
    "video_vae.safetensors",
    "geometry/config.json",
    "geometry/calibration.npz",
)


def git_file(revision, name):
    return subprocess.check_output(["git", "show", revision + ":" + name], cwd=ROOT)


def exact_replace(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Unexpected probe anchor in {path.name}")
    path.write_text(source.replace(old, new))


def assemble(participant, weights, source):
    build(participant, weights)
    hashes = inventory(weights)
    if source is not None:
        router = HERE / "router.py"
        if digest(router.read_bytes()) != LOCK["router_sha256"]:
            raise ValueError("Frozen router differs")
        if digest(source.read_bytes()) != LOCK["source_zip_sha256"]:
            raise ValueError("Learned source archive differs")
        receipt = LOCK["learning_receipt"]
        expected = json.loads(
            git_file(receipt, "training/act_flux_bolt/evidence/participant-files.json")
        )
        with zipfile.ZipFile(source) as archive:
            if sorted(archive.namelist()) != sorted(expected):
                raise ValueError("Learned source inventory differs")
            for name, sha in expected.items():
                data = archive.read(name)
                if digest(data) != sha:
                    raise ValueError(name)
                target = participant / name
                if name == "manifest.json":
                    continue
                if target.exists() and target.read_bytes() != data:
                    raise ValueError("Shared module differs: " + name)
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(data)
        shutil.copyfile(router, participant / "public_router.py")
        manifest = participant / "manifest.json"
        meta = json.loads(manifest.read_bytes())
        meta["entry_point"] = "public_router:PublicParticipant"
        manifest.write_text(json.dumps(meta) + "\n")
        learned = json.loads(
            git_file(receipt, "training/act_flux_bolt/evidence/runtime.json")
        )["snapshot_files"]
        hashes.update({k: learned[k] for k in REQUIRED})
    return {"submission": inventory(participant), "weights": hashes}


def launch(args, stage):
    from tools.candidate_parity import gate

    if gate.digest(Path(gate.__file__).read_bytes()) != digest(
        git_file(LOCK["parity"], "tools/candidate_parity/gate.py")
    ):
        raise ValueError("Wrong parity build primitive")
    config = json.loads((ROOT / "configs/participant_pack.json").read_text())
    if digest(args.pack.read_bytes()) != config["archive_sha256"]:
        raise ValueError("Pack differs")
    participant = stage / "participant"
    inputs = assemble(participant, args.weights, args.source)
    arm = "baseline" if not args.source else "candidate"
    out = args.output / args.bank / arm / args.task
    out.mkdir(parents=True, exist_ok=False)
    receipt = out / "inputs.json"
    receipt.write_text(json.dumps(inputs, indent=2, sort_keys=True))
    pilot = stage / "pilot"
    with zipfile.ZipFile(args.pack) as pack:
        prefix = config["archive_root"]
        release = json.loads(pack.read(prefix + "/runtime/release.json"))["image"]
        for member, parts in archive_members(pack, prefix):
            if not member.is_dir() and parts[0] in {"engine", "runner", "checks"}:
                target = pilot.joinpath(*parts)
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(pack.read(member))
    shutil.copyfile(ROOT / "infra/modal/worker.py", pilot / "worker.py")
    # Evaluator-only passive recording of 50 ms means and goal violations that the HTTP
    # client otherwise reduces to an episode maximum and a composite placement score.
    engine = pilot / "engine/rc_engine/tasks/tabletop.py"
    shutil.copyfile(HERE / "observe.py", engine.with_name("public_eight_observer.py"))
    exact_replace(
        engine,
        "            for key, value in means.items():",
        "            from .public_eight_observer import force\n"
        "            force(self, means)\n            for key, value in means.items():",
    )
    exact_replace(
        engine,
        "        result = self._result(obs, success, ev)",
        "        result = self._result(obs, success, ev)\n"
        "        from .public_eight_observer import placement\n        placement(self, ev, result)",
    )
    requirements = stage / "requirements.txt"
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
            str(requirements),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    probe = stage / "run88_probe.py"
    shutil.copyfile(ROOT / "infra/modal/run88/probe.py", probe)
    exact_replace(probe, '"872410-872413"', "os.environ['PUBLIC_SEEDS']")
    exact_replace(
        probe,
        '                "--seeds",',
        '                "--act-timeout", "90", "--seeds",',
    )
    image_ref = release["repository"] + "@" + release["platform_digests"]["linux/amd64"]
    image = (
        modal.Image.from_registry(
            image_ref, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
        )
        .add_local_file(requirements, "/opt/engine-requirements.txt", copy=True)
        .run_commands(
            "mkdir -p /scratch/tmp /scratch/home",
            "python -m pip install --disable-pip-version-check --require-hashes --no-deps "
            "--target /opt/engine-deps -r /opt/engine-requirements.txt",
        )
        .add_local_dir(participant, "/submission")
        .add_local_dir(args.weights, "/calibration")
        .add_local_dir(pilot, "/pilot")
        .add_local_file(receipt, "/gate/inputs.json")
        .add_local_file(probe, "/gate/run88_probe.py")
        .add_local_file(HERE / "probe.py", "/gate/probe.py")
    )
    seeds = LOCK[args.bank]
    env = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "__EGL_VENDOR_LIBRARY_FILENAMES": "/scratch/nvidia-egl.json",
        "HOME": "/scratch/home",
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": "/scratch/home/hf",
        "XDG_CACHE_HOME": "/scratch/home/xdg",
        "F3_NATTEN_BACKEND": "flex-fna",
        "OMP_NUM_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PUBLIC_TASK": args.task,
        "PUBLIC_SEEDS": ",".join(map(str, seeds)),
    }
    volumes = {}
    if args.source:
        volume = modal.Volume.from_name(
            "reality-check-flux3-pilot", create_if_missing=False
        )
        volumes["/snapshot"] = volume.with_mount_options(
            sub_path=SNAPSHOT, read_only=True
        )
    with modal.App("dex7-public-eight-" + arm).run(environment_name="main") as app:
        sb = modal.Sandbox.create(
            "/opt/venv/bin/python",
            "-u",
            "/gate/probe.py",
            app=app,
            image=image,
            volumes=volumes,
            block_network=True,
            gpu="RTX-PRO-6000",
            env=env,
            cpu=4,
            memory=24576,
            timeout=900,
        )
        info = {
            "utc": datetime.now(UTC).isoformat(),
            "image": image_ref,
            "app": app.app_id,
            "sandbox": sb.object_id,
            "pack": config["archive_sha256"],
            "seeds": seeds,
            "task": args.task,
            "bank": args.bank,
            "arm": arm,
            "identity": {k: identity(v) for k, v in inputs.items()},
        }
        (out / "launch.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info), flush=True)
        try:
            with (out / "events.jsonl").open("x") as log:
                for line in sb.stdout:
                    key, payload = line.split(" ", 1)
                    print(json.dumps([key, json.loads(payload)]), file=log, flush=True)
                    print(key, flush=True)
            sb.wait(raise_on_termination=False)
            if sb.returncode:
                raise RuntimeError(sb.stderr.read())
        finally:
            sb.terminate()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pack", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("task", choices=LOCK["tasks"])
    cli.add_argument("--bank", choices=("primary", "confirmation"), default="primary")
    cli.add_argument("--source", type=Path)
    args = cli.parse_args()
    if args.bank == "confirmation":
        from evaluation.public_eight.compare import compare

        if not compare(args.output, "primary")["pass"]:
            raise SystemExit("Primary gate failed")
    with tempfile.TemporaryDirectory() as tmp:
        launch(args, Path(tmp))
