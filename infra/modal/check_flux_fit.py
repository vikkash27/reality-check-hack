"""Stage or gate a private fitted FLUX export on Modal. No public publishing."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import platform
import re
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

if __name__ != "__main__" or sys.argv[1:] not in (["_worker"], ["_cpu"]):
    from training.package_flux_fit import BASE, FIT, ROOT, V1_RECIPE, package_source

VOLUME = "reality-check-flux3-pilot"
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"


def snapshot_path(recipe):
    return f"exports/ur12e_projection/{recipe}"


def collect(sandbox, directory):
    try:
        with (directory / "stdout.log").open("w") as log:
            for line in sandbox.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
        sandbox.wait(raise_on_termination=False)
        errors = sandbox.stderr.read()
        (directory / "stderr.log").write_text(errors)
        if sandbox.returncode:
            print(errors[-4500:], file=sys.stderr)
        return sandbox.returncode
    finally:
        sandbox.terminate()


def stage(args):
    import modal
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    image = modal.Image.debian_slim(python_version="3.12").add_local_file(
        ROOT / "training/package_flux_fit.py", "/stage/exporter.py")
    with modal.App("rc-private-fit-stage").run(environment_name="main") as app:
        sandbox = modal.Sandbox.create(
            "python", "-u", "/stage/exporter.py", "weights", "--base", f"/flux/models/{BASE}",
            "--fit", f"/flux/runs/{args.fit}", "--dest", "/flux/" + snapshot_path(args.recipe),
            "--recipe-sha", args.recipe, app=app, image=image, cpu=4, memory=4096, timeout=1500,
            volumes={"/flux": volume}, block_network=True)
        data = {"app_id":app.app_id, "sandbox_id":sandbox.object_id, "volume":VOLUME,
                "snapshot":snapshot_path(args.recipe), "fit":args.fit, "gpu":None}
        (directory / "launch.json").write_text(json.dumps(data, indent=2))
        status = collect(sandbox, directory)
    if status == 0:
        manifest = b"".join(volume.read_file(snapshot_path(args.recipe) + "/snapshot_manifest.json"))
        (directory / "snapshot_manifest.json").write_bytes(manifest)
    return status


MAKE_URL = "https://deb.debian.org/debian/pool/main/m/make-dfsg/make_4.3-4.1_amd64.deb"
MAKE_SHA = "a1a83af8cbd854af887b72ad196b1f4af58387815e21ced1000253a116a46e2a"


def audit_make(destination):
    # The judged image omits make. Stage the checksum-pinned QA tool independently of policy source.
    with urlopen(MAKE_URL, timeout=30) as response:
        deb = response.read()
    if hashlib.sha256(deb).hexdigest() != MAKE_SHA:
        raise ValueError("GNU Make package digest mismatch")
    package = destination.with_suffix(".deb")
    package.write_bytes(deb)
    data = subprocess.check_output(["ar", "p", package, "data.tar.xz"])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        destination.write_bytes(archive.extractfile("./usr/bin/make").read())
    destination.chmod(0o755)


def gate(args):
    import modal

    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    snapshot = snapshot_path(args.recipe)
    raw_manifest = b"".join(volume.read_file(snapshot + "/snapshot_manifest.json"))
    manifest = json.loads(raw_manifest)
    if (manifest["fit"] != args.fit or manifest["files"]["recipe.json"]["sha256"] != args.recipe
            or len(manifest["files"]) != 22):
        raise ValueError("CPU export is missing or does not match the requested fit")
    source = package_source(ROOT, args.revision, args.upstream, directory / "submission")
    if not (source / "policy/backends/flux_projection.py").is_file():
        raise ValueError("Selected team commit does not implement the fitted runtime")
    files = {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(source.rglob("*")) if p.is_file()}
    source_digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    (directory / "source_manifest.json").write_text(json.dumps(files, sort_keys=True, indent=2))
    make = directory / "make"
    audit_make(make)
    image = (modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
             .add_local_dir(source, "/submission").add_local_file(make, "/audit/make")
             .add_local_file(Path(__file__).resolve(), "/audit/check_flux_fit.py"))
    cpu_only = args.command == "preflight"
    timeout = 180 if cpu_only else args.timeout
    gpu = None if cpu_only else "RTX-PRO-6000"
    with modal.App("rc-private-fitted-model-gate").run(environment_name="main") as app:
        sandbox = modal.Sandbox.create(
            "/usr/bin/setpriv", "--reuid=10001", "--regid=10001", "--clear-groups",
            "/usr/bin/env", "-u", "PYTHONPATH", "/opt/venv/bin/python",
            "-I", "-u", "/audit/check_flux_fit.py", "_cpu" if cpu_only else "_worker", app=app, image=image, gpu=gpu,
            cpu=4, memory=16384 if cpu_only else 65536, timeout=timeout, block_network=True, workdir="/submission",
            volumes={"/weights":volume.with_mount_options(read_only=True, sub_path="/" + snapshot)},
            env={"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","F3_NATTEN_BACKEND":"flex-fna",
                 "PYTHONDONTWRITEBYTECODE":"1","HOME":"/scratch/home","TMPDIR":"/scratch/tmp",
                 "HF_HOME":"/scratch/hf","PYTHONPATH":"","RC_WEIGHTS_DIR":"/weights"})
        record = {"app_id":app.app_id, "sandbox_id":sandbox.object_id, "image":IMAGE, "gpu":gpu,
                  "timeout_s":timeout, "no_network":True, "fit":args.fit, "volume":VOLUME,
                  "snapshot_subpath":snapshot, "snapshot_manifest_sha256":hashlib.sha256(raw_manifest).hexdigest(),
                  "source_revision":args.revision, "source_manifest_sha256":source_digest,
                  "audit_make_deb_sha256":MAKE_SHA}
        launch = directory / "launch.json"
        launch.write_text(json.dumps(record, indent=2))
        started = time.monotonic()
        status = collect(sandbox, directory)
        record.update(status=status, elapsed_s=round(time.monotonic()-started, 2))
        launch.write_text(json.dumps(record, indent=2))
    return status


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request("http://127.0.0.1:8080" + path, data=data, headers={"Content-Type":"application/json"})
    with urlopen(req, timeout=70) as response:
        return json.load(response), response.headers


def http_check():
    samples = Path("/submission/scripts/sample_obs")
    views = ("wrist", "left", "right")

    def images(prefix):
        return {v:base64.b64encode((samples / f"{prefix}{v}.jpg").read_bytes()).decode() for v in views}

    obs = {"schema_version":3, "episode_id":"private-fitted-model", "step":0, "task_id":"bolt_to_tray",
           "instruction":"Move the bolt to the tray.", "images":images(""), "goal":images("goal-"),
           "proprio":{"joint_pos":[-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307],
                      "joint_vel":[0.]*6,"gripper":.9968,"ee_pos":[.5254,-.0664,.3974],
                      "ee_quat":[-.00399741,.00645401,.99997064,-.0010422]}}
    command = [sys.executable, "-I", "-m", "rc_runtime", "--submission", "/submission", "--host", "127.0.0.1"]
    process = subprocess.Popen(command, cwd="/scratch")
    try:
        started = time.monotonic()
        while time.monotonic()-started < 180 and process.poll() is None:
            try:
                ready, _ = request("/readyz")
                if ready.get("error"):
                    raise RuntimeError(str(ready))
                if ready.get("ready"):
                    break
            except URLError:
                pass
            time.sleep(.5)
        else:
            raise RuntimeError("The independently launched policy failed to become ready")
        load_s = time.monotonic()-started
        start = time.monotonic()
        body, headers = request("/act", obs)
        act_s = time.monotonic()-start
        if (body["episode_id"] != obs["episode_id"] or body["step"] != 0 or
                headers.get("X-RC-Episode-Id") != obs["episode_id"] or headers.get("X-RC-Step") != "0"):
            raise ValueError("Incorrect response echo")
        rows = body["action"]["actions"]
        import math
        if len(rows) != 16 or any(row["type"] != "joint_delta" or len(row["values"]) != 6
                or not all(math.isfinite(v) and abs(v)<=.05 for v in row["values"])
                or not 0 <= row["gripper"] <= 1 for row in rows):
            raise ValueError("HTTP policy did not produce a bounded 16 x 7 action chunk")
        repeated, _ = request("/act", obs)
        if repeated != body:
            raise ValueError("Duplicate /act response differs")
        print("HTTP_RESULT " + json.dumps({"ready":ready,"load_s":round(load_s,3),"act_s":round(act_s,3),
              "rows":len(rows),"first_row":rows[0], "action_sha256":hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
              "duplicate_identical":True}), flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def worker(cpu_only=False):
    print(json.dumps({"uid":os.getuid(), "gid":os.getgid(), "machine":platform.machine(),
                      "external_pythonpath":os.environ.get("PYTHONPATH")}), flush=True)
    if os.getuid() != 10001 or platform.machine() != "x86_64" or os.environ.get("PYTHONPATH"):
        raise ValueError("Gate requires isolated UID 10001 on amd64 without external PYTHONPATH")
    for name in ("tmp", "home", "hf"):
        (Path("/scratch") / name).mkdir(parents=True, exist_ok=True)
    subprocess.run(["/audit/make", "--version"], check=True)
    subprocess.run([sys.executable, "-I", "-m", "rc_runtime", "--selfcheck", "--submission", "/submission"], check=True)
    if cpu_only:
        subprocess.run(["/audit/make", "-n", "model-check", "WEIGHTS=/weights"], cwd="/submission", check=True)
        subprocess.run([sys.executable, "tools/preflight.py"], cwd="/submission", check=True)
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd="/submission", check=True)
        from rc_runtime import loader
        policy = loader.resolve_entry("/submission", "policy.entrypoint:TeamPolicy", loader.load_reserved_modules(env={}))
        from policy.backends.flux_projection import validate_snapshot
        root = Path("/weights")
        validate_snapshot(root, json.loads((root / "policy_config.json").read_text()))
        import flux_action
        assert Path(flux_action.__file__).resolve().is_relative_to(Path("/submission/flux_action").resolve())
        print("CPU_PREFLIGHT validated snapshot, packaged upstream imports, source tests and " + type(policy).__name__, flush=True)
        return
    subprocess.run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],check=True)
    subprocess.run(["/audit/make","model-check","WEIGHTS=/weights",f"PYTHON={sys.executable}"],
                   cwd="/submission", check=True)
    http_check()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for command in ("stage", "preflight", "gate"):
        sub = commands.add_parser(command)
        sub.add_argument("--fit", default=FIT)
        sub.add_argument("--recipe", default=V1_RECIPE)
        sub.add_argument("--output", type=Path, required=True)
        if command != "stage":
            sub.add_argument("--timeout", default=600, type=int, choices=range(1,601), metavar="SECONDS")
            sub.add_argument("--revision", required=True)
            sub.add_argument("--upstream", type=Path, required=True)
    return cli


if __name__ == "__main__":
    if sys.argv[1:] in (["_worker"], ["_cpu"]):
        worker(cpu_only=sys.argv[1] == "_cpu")
        raise SystemExit(0)
    cli = parser()
    args = cli.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.recipe) or not re.fullmatch(r"[A-Za-z0-9_-]+", args.fit):
        cli.error("Use a SHA-256 recipe digest and one fit directory name")
    raise SystemExit(stage(args) if args.command == "stage" else gate(args))
