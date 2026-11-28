"""Run a configured public seed bank and capture a comparison-ready bundle."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

from evaluation import compare as ev
from tools.import_participant_pack import verify_tree

RELEASE_PATH = ev.ROOT / "docs/competition/runtime/release.json"
READY_TIMEOUT = 60
POLICY_READY_TIMEOUT = 1800
ACT_TIMEOUT = 10
WARMUP_ACTS = 3
NATIVE_ENV = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "MUJOCO_GL")
ENGINE_ENV = ("RC_EMBODIMENT", "RC_CAMERA_POSES", "RC_GRIPPER_SPACER_M",
              "RC_AUDIENCE_CAMERAS", "RC_RENDER_OFFSAMPLES", "RC_SAFETY_STOP", "MUJOCO_GL")


def command_output(command, **kwargs):
    result = subprocess.run(command, text=True, capture_output=True, check=False, **kwargs)
    if result.returncode:
        raise ValueError(f"{shlex.join(command)} exited {result.returncode}: {result.stderr.strip()}")
    return result.stdout.strip()


def clean_revision(output):
    command = ["git", "-C", str(ev.ROOT)]
    ev.require(not command_output([*command, "status", "--porcelain"]),
               "commit the policy and bank runner before launching a bank")
    if output.is_relative_to(ev.ROOT):
        ignored = subprocess.run([*command, "check-ignore", "-q", str(output / "report.json")])
        ev.require(ignored.returncode == 0, "--output must be outside the repository or in a Git-ignored directory")
    return command_output([*command, "rev-parse", "--verify", "HEAD"])


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def engine_evidence(args, tasks, env):
    with urlopen(args.engine.rstrip("/") + "/readyz", timeout=5) as response:
        ready = json.load(response)
    ev.require(ready.get("ready") is True and ready.get("schema_version") == 3
               and ready.get("scorer") == "engine-v2",
               f"engine must be ready with schema 3 and engine-v2: {ready}")
    ev.require(set(tasks).issubset(ready["tasks"]), "engine does not serve both configured public tasks")
    build = ready["build"]
    ev.require(build.get("safety_stop") in ("measure", "enforce"), "engine did not report a safety-stop mode")
    revision = args.engine_revision
    observed = {"build": build}
    container_id = None
    if args.engine_container:
        info, = json.loads(command_output(
            ["docker", "container", "inspect", args.engine_container], env=env))
        ev.require(info["State"]["Running"], "the specified engine container is stopped")
        label = (info["Config"].get("Labels") or {}).get("org.opencontainers.image.revision")
        if label and re.fullmatch("[0-9a-f]{40}", label):
            ev.require(revision in (None, label), "--engine-revision differs from the engine image label")
            revision = label
        container_id = info["Id"]
        container_env = dict(value.split("=", 1) for value in info["Config"]["Env"])
        observed.update(image_id=info["Image"], command=info["Args"],
                        environment={key: container_env[key] for key in ENGINE_ENV if key in container_env},
                        devices=info["HostConfig"].get("DeviceRequests"))
    ev.require(revision is not None, "pass --engine-revision for an engine without a 40-character Docker revision label")
    ev.revision(revision, "engine revision", "[0-9a-f]{40}")
    return revision, observed, container_id


def machine_info(args, env):
    machine = platform.machine().lower()
    arch = {"aarch64": "arm64", "x86_64": "amd64"}.get(machine, machine)
    system = platform.system().lower()
    cpu = platform.processor() or machine
    if system == "darwin":
        cpu = command_output(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif Path("/proc/cpuinfo").is_file():
        match = re.search(r"^(?:model name|Hardware)\s*:\s*(.+)$",
                          Path("/proc/cpuinfo").read_text(), re.MULTILINE)
        if match:
            cpu = match[1]
    hardware = {"cpu": cpu, "logical_cpus": os.cpu_count(), "accelerators": []}
    if args.mode != "native":
        daemon = json.loads(command_output(["docker", "info", "--format", "{{json .}}"], env=env))
        hardware.update(docker_cpus=daemon["NCPU"], docker_memory_bytes=daemon["MemTotal"],
                        docker_os=daemon["OperatingSystem"])
        # The official launcher selects the execution image from its own architecture.
        if args.mode == "desktop":
            machine = daemon["Architecture"].lower()
            arch = {"aarch64": "arm64", "x86_64": "amd64"}.get(machine, machine)
        system = "linux"
    if args.gpus != "none" or (args.mode == "native" and shutil.which("nvidia-smi")):
        argv = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
        if args.gpus not in ("all", "none"):
            argv += ["--id", args.gpus]
        hardware["accelerators"] = command_output(argv, env=env).splitlines()
        ev.require(hardware["accelerators"], "nvidia-smi did not report the requested GPU allocation")
    elif args.mode == "native" and system == "darwin" and arch == "arm64":
        hardware["accelerators"] = ["integrated Apple GPU"]
    return f"{system}/{arch}", hardware


def runtime_inventory(python, cwd, env):
    return json.loads(command_output([python, "-c", """
import hashlib
import importlib.metadata as metadata
import json
import platform
import sys
print(json.dumps({
    "implementation": sys.implementation.name,
    "version": sys.version,
    "interpreter_sha256": hashlib.file_digest(open(sys.executable, "rb"), "sha256").hexdigest(),
    "platform": platform.platform(),
    "packages": sorted({(d.metadata["Name"], d.version) for d in metadata.distributions()}),
}))
"""], cwd=cwd, env=env))


def pack_source_digests(pack, env):
    return json.loads(command_output([sys.executable, "-c", """
import json
from pathlib import Path
import sys
pack = Path(sys.argv[1])
sys.path.insert(0, str(pack / "checks/rc_checks"))
from rc_checks import tree_sha256
paths = ("runner/rc_runner", "practice", "checks/rc_checks/rc_checks")
if not all((pack / path / "__init__.py").is_file() for path in paths):
    sys.exit("participant pack is missing practice, runner or checks source")
print(json.dumps({path: tree_sha256(pack / path) for path in paths}))
""", str(pack)], env=env))


def weights_digest(python, pack, weights, env):
    ev.require(weights.is_dir(), f"weights directory does not exist: {weights}")

    def raise_walk_error(exc):
        raise exc

    for directory, dirs, files in os.walk(weights, onerror=raise_walk_error):
        if Path(directory) == weights and ".cache" in dirs:
            dirs.remove(".cache")  # The official manifest excludes the top-level cache.
        for name in dirs + files:
            path = Path(directory) / name
            ev.require(not path.is_symlink() and (path.is_dir() or stat.S_ISREG(path.stat().st_mode)),
                       f"weights must be materialized regular files: {path}")
    return command_output([python, "-c", """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from rc_checks import snapshot_manifest
manifest = snapshot_manifest(Path(sys.argv[2]))
if not manifest["files"]:
    sys.exit("weights directory contains no snapshot files")
print(manifest["manifest_sha256"])
""", str(pack / "checks/rc_checks"), str(weights)], env=env)


@contextmanager
def native_policy(command, output, env):
    log = output / "policy.log"
    with log.open("wb") as stream:
        child = subprocess.Popen(command, cwd=ev.ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + READY_TIMEOUT
            with log.open(errors="replace") as lines:
                while time.monotonic() < deadline and child.poll() is None:
                    for line in lines:
                        match = re.match(r"Local SDK server: (http://127\.0\.0\.1:[0-9]+); ", line)
                        if match:
                            break
                    else:
                        time.sleep(0.1)
                        continue
                    yield match[1]
                    return
            raise ValueError("native policy did not announce its port; see policy.log")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def run_launcher(command, cwd, env, output, record, *, desktop=False):
    record["command"] = command
    record["cwd"] = str(cwd)
    write_json(output / "run.json", record)
    log = output / "practice.log"
    try:
        with (output / "report.json").open("xb") as report, log.open("xb") as stderr:
            print(shlex.join(command), file=sys.stderr, flush=True)
            return subprocess.run(command, cwd=cwd, env=env, stdout=report, stderr=stderr).returncode
    finally:
        if desktop and log.is_file():
            with log.open(errors="replace") as lines:
                for line in lines:
                    prefix = "Practice output: "
                    if line.startswith(prefix):
                        staging = Path(line[len(prefix):].strip())
                        record["desktop_staging"] = str(staging)
                        if staging.parent == ev.ROOT / ".local/runs" and (staging / "journals").is_dir():
                            # The helper mounts its generated run directory in the Linux VM.
                            shutil.move(str(staging / "journals"), output / "journals")
                        break


def finish_bundle(output, context, expected, config, pack, release, release_hash):
    report, report_hash = ev.read_object(output / "report.json")
    ev.require(report.get("error") is None, f"practice failed: {report.get('error')}")
    ev.require(report["scorer"] == "engine-v2", "report has no valid engine-v2 score")
    ev.validate_context(report, context, context["bank"], config, pack, release, release_hash)
    ev.index_episodes(report, expected, context["settings"])
    if context["execution_mode"] == "official-image":
        for key in ("image_manifest_digest", "image_platform_digest", "tree_sha256"):
            context[key] = report["provenance"][key]
    context["settings_sha256"] = digest(context["settings"])
    write_json(output / "context.json", {**context, "report_sha256": report_hash})


def run_bank(args, output, record):
    git_sha = clean_revision(output)
    config, config_hash = ev.read_object(ev.ROOT / "configs/evaluation.json")
    pack_config, _ = ev.read_object(ev.ROOT / "configs/participant_pack.json")
    release, release_hash = ev.read_object(RELEASE_PATH)
    bank_cases = ev.public_cases(config, args.bank)
    tasks, seeds = config["public_tasks"], config[args.bank]["seeds"]
    if args.seed_limit is not None:
        ev.require(args.seed_limit < len(seeds), "--seed-limit must select fewer seeds than the bank")
        seeds = seeds[:args.seed_limit]
    expected = {(task, seed) for task in tasks for seed in seeds}
    pack = args.pack or ev.ROOT / pack_config["import_destination"]
    verify_tree(pack, pack_config)
    ev.require((pack / "runtime/release.json").read_bytes() == RELEASE_PATH.read_bytes(),
               "pack and checkout release manifests differ")

    runner = str(pack / "runner/.venv/bin/python")
    if args.mode != "desktop":
        ev.require(Path(runner).is_file(), f"prepare the runner first: cd {pack / 'runner'} && uv sync --group practice")
    env = {name: value for name, value in os.environ.items()
           if name not in ("PYTHONPATH", "PYTHONHOME", "RC_DOCKER_BIN") and not name.startswith("RC_POLICY_")}
    env.update(PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    engine = engine_evidence(args, tasks, env)
    engine_revision, engine_settings, container_id = engine
    platform_name, hardware = machine_info(args, env)
    weights = weights_digest(sys.executable, pack, args.weights, env)
    source_digests = pack_source_digests(pack, env)
    settings = {
        "judged": True, "scenario_seconds": config["local_act_budget_seconds"], "max_steps": args.max_steps,
        "camera_configuration": "three_view", "room": None, "act_timeout": ACT_TIMEOUT, "warmup_acts": WARMUP_ACTS,
        "safety_stop": engine_settings["build"]["safety_stop"], "engine": engine_settings,
        "ready_timeout": POLICY_READY_TIMEOUT if args.mode == "native" else READY_TIMEOUT,
        "pack_sources": source_digests,
    }
    diagnostic = expected != bank_cases or args.max_steps is not None or settings["safety_stop"] == "enforce"
    context = {
        "bank": args.bank, "evaluation_config_sha256": config_hash, "git_sha": git_sha,
        "pack_revision": pack_config["published_from"], "release_sha256": release_hash,
        "engine_revision": engine_revision, "engine_container_id": container_id,
        "platform": platform_name, "hardware": json.dumps(hardware, sort_keys=True),
        "hardware_sha256": digest(hardware),
        "engine_evidence_sha256": digest({"revision": engine_revision, **engine_settings}),
        "weights_manifest_sha256": weights, "settings": settings,
        "execution_mode": "native" if args.mode == "native" else "official-image",
        "scope": "modified public scenarios" if diagnostic else "standard public scenarios",
        "selected_seeds": seeds, "selected_cases": len(expected), "configured_cases": len(bank_cases),
    }
    flags = ["--engine", args.engine, "--tasks", ",".join(tasks), "--seeds", ",".join(map(str, seeds)),
             "--judged", "--scenario-seconds", str(settings["scenario_seconds"]),
             "--act-timeout", str(ACT_TIMEOUT), "--warmup-acts", str(WARMUP_ACTS),
             "--ready-timeout", str(settings["ready_timeout"])]
    if args.max_steps is not None:
        flags += ["--max-steps", str(args.max_steps)]
    journal = ["--journal-dir", str(output / "journals")]
    record["context"] = context
    if args.mode == "native":
        policy = [args.policy_python, "-u", str(ev.ROOT / "tools/serve_policy.py"),
                  "--weights", str(args.weights), "--port", "0"]
        settings["policy_environment"] = {name: env[name] for name in NATIVE_ENV if name in env}
        runtime = {"policy": runtime_inventory(args.policy_python, ev.ROOT, env),
                   "runner": runtime_inventory(runner, pack / "runner", env)}
        context["runtime_revision"] = digest(runtime)
        write_json(output / "runtime.json", runtime)
        record["policy_command"] = policy
        write_json(output / "run.json", record)
        with native_policy(policy, output, env) as url:
            command = [runner, "-m", "rc_runner.practice", "--policy", url, *flags, *journal]
            status = run_launcher(command, pack / "runner", env, output, record)
    else:
        # Image launch uses the published limits, with explicit GPU, memory and readiness overrides.
        settings.update(gpus=args.gpus, memory=args.memory, policy_ready_timeout=POLICY_READY_TIMEOUT)
        flags += ["--gpus", args.gpus, "--memory", args.memory,
                  "--policy-ready-timeout", str(POLICY_READY_TIMEOUT), "--print-argv"]
        if args.mode == "desktop":
            command = [str(ev.ROOT / "tools/practice_desktop.sh"), str(args.weights), *flags]
            status = run_launcher(command, ev.ROOT, env, output, record, desktop=True)
        else:
            command = [runner, "-m", "practice", "run", "--repo", str(ev.ROOT),
                       "--release", str(RELEASE_PATH), "--weights-dir", str(args.weights), *flags, *journal]
            status = run_launcher(command, pack, env, output, record)
    record["launcher_exit"] = status
    ev.require(status == 0, f"practice launcher exited {status}; see practice.log and any saved report or journals")
    ev.require(engine_evidence(args, tasks, env) == engine, "engine identity or settings changed during the run")
    ev.require(weights_digest(sys.executable, pack, args.weights, env) == weights,
               "weights snapshot changed during the run")
    ev.require(pack_source_digests(pack, env) == source_digests, "participant pack sources changed during the run")
    ev.require(clean_revision(output) == git_sha, "policy checkout changed during the run")
    finish_bundle(output, context, expected, config, pack_config, release, release_hash)
    print(f"{args.bank}: {len(expected)}/{len(bank_cases)} configured cases, {context['scope']}")


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, choices=ev.BANKS)
    parser.add_argument("--mode", required=True, choices=("native", "image", "desktop"))
    parser.add_argument("--engine", required=True, help="HTTP origin of your dedicated, already-running public engine")
    parser.add_argument("--engine-revision", help="source commit of the running engine (or use a labeled Docker engine)")
    parser.add_argument("--engine-container", help="local Docker engine container to inspect")
    parser.add_argument("--weights", required=True, type=Path, help="complete local snapshot")
    parser.add_argument("--output", required=True, type=Path, help="new bundle directory")
    parser.add_argument("--pack", type=Path, help="override the local participant pack for native or Linux image runs")
    parser.add_argument("--policy-python", default=sys.executable, help="interpreter for the native SDK policy")
    parser.add_argument("--gpus", default="none", help="Linux image GPU allocation: none, all, or a device list")
    parser.add_argument("--memory", default="100g", help="image policy container memory limit")
    parser.add_argument("--max-steps", type=positive_int, help="cap each episode for diagnostics")
    parser.add_argument("--seed-limit", type=positive_int, help="run the first N bank seeds per task for diagnostics")
    args = parser.parse_args()
    url = urlsplit(args.engine)
    if url.scheme != "http" or not url.hostname or url.username is not None or url.path not in ("", "/") or url.query or url.fragment:
        parser.error("--engine must be an HTTP origin, e.g. http://127.0.0.1:8090")
    if args.mode == "desktop" and (platform.system() != "Darwin" or args.pack is not None):
        parser.error("desktop mode requires macOS and the participant pack imported in this checkout")
    if args.mode != "image" and args.gpus != "none":
        parser.error("--gpus applies only to Linux image mode")
    if args.mode == "image" and platform.system() != "Linux":
        parser.error("image mode requires Linux; use desktop or native on macOS")
    args.weights = args.weights.expanduser().resolve()
    if args.pack is not None:
        args.pack = args.pack.expanduser().resolve()
    if "/" in args.policy_python:
        # Preserve interpreter symlinks: resolving a venv's Python would bypass that venv.
        args.policy_python = os.path.abspath(os.path.expanduser(args.policy_python))
    output = args.output.expanduser().resolve()
    if output.is_relative_to(args.weights):
        parser.error("--output must be outside the weights snapshot")
    try:
        output.mkdir(parents=True)
    except OSError as exc:
        parser.exit(2, f"cannot reserve new bundle {output}: {exc}\n")
    record = {"status": "running", "bank": args.bank, "mode": args.mode, "engine_url": args.engine,
              "weights_directory": str(args.weights)}
    write_json(output / "run.json", record)
    print(f"Bank bundle: {output}", file=sys.stderr, flush=True)
    try:
        run_bank(args, output, record)
    except (OSError, ValueError, KeyError, TypeError, KeyboardInterrupt) as exc:
        record.update(status="failed", error=str(exc) or "interrupted")
        write_json(output / "run.json", record)
        parser.exit(2, f"bank run failed: {record['error']}\n")
    record["status"] = "complete"
    write_json(output / "run.json", record)


if __name__ == "__main__":
    main()
