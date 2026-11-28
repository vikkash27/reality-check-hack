"""Capture public practice with a committed controller or an existing loopback policy."""

import argparse
from contextlib import redirect_stdout
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlsplit

from evaluation.bench_server import ROOT, TASKS, engine_url, write_json


def serve_policy(participant, sdk, weights, port_file, port=0):
    sys.path[:0] = [str(sdk), str(participant)]
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    from rc_sdk.contract import check_manifest_schema
    from rc_sdk.server import PolicyServer, import_policy

    class LoopbackPolicyServer(PolicyServer):
        def server_bind(self):
            self.server_address = ("127.0.0.1", port)
            super().server_bind()

    manifest = json.loads((participant / "manifest.json").read_text())
    check_manifest_schema(manifest)
    with LoopbackPolicyServer(0, import_policy(manifest["entry_point"])) as server:
        server.start_load()
        write_json(port_file, server.server_address[1])
        server.serve_forever()


def native_report(args, engine, policy):
    from rc_runner.episode import EpisodeSettings
    from rc_runner.practice import parse_seeds, practice, report, startup_and_warmup

    seeds = parse_seeds(args.seeds)
    startup = startup_and_warmup(engine, policy, task_id=args.tasks[0], acts=3, ready_timeout=120)
    ready = engine.readyz()
    settings = EpisodeSettings(
        judged=True, episode_timeout=60, max_steps=args.max_steps,
        camera_configuration="three_view", journal_image_every=args.images_every,
    )
    score, episodes, failure = practice(
        engine, policy, tasks_filter=args.tasks, seeds=seeds, settings=settings,
        journal_dir=args.output / "journals",
        episode_options={"room": args.room} if args.room else None,
    )
    if failure:
        score.update(total=None, error=failure)
    result = report(score, episodes, startup)
    result.update(
        label=args.label,
        act_budget_s=60,
        protocol={
            "execution": args.execution,
            "platform": platform.machine(), "pack": (args.pack / "PUBLISHED_FROM").read_text().strip(),
            "engine": ready["build"], "profile": "public", "camera_configuration": "three_view",
            "tasks": args.tasks, "seeds": seeds, "room": args.room,
            "max_steps": args.max_steps or 1200, "act_budget_s": 60, "image_every": args.images_every,
            "timing": "HTTP /act elapsed time; untimed warmup excluded", "official_submission": False,
            "runtime_image": args.runtime_image,
        },
        provenance={
            "git_sha": args.revision, "hf_sha": args.weights_revision,
            "image_platform_digest": args.runtime_image,
        },
    )
    if args.weights:
        result["provenance"]["weights_files"] = {
            path.relative_to(args.weights).as_posix(): file_hash(path)
            for path in sorted(args.weights.rglob("*")) if path.is_file()
        }
    write_json(args.output / "report.json", result)
    return int(bool(failure))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_endpoints(args, policy_url):
    from rc_runner.engine_client import EngineClient
    from rc_runner.policy_client import PolicyClient
    from rc_runner.practice import wait_for_engine

    engine = EngineClient(args.engine)
    policy = PolicyClient(policy_url, act_timeout=10, connect_timeout=5, retries=0)
    try:
        wait_for_engine(engine, 120, args.engine)
        return native_report(args, engine, policy)
    finally:
        engine.close()
        policy.close()


def run(args):
    sys.path[:0] = [str(args.pack / "runner"), str(args.pack / "checks/rc_checks")]
    args.output.mkdir(parents=True)
    (args.output / "journals").mkdir()
    if args.policy:
        return run_endpoints(args, args.policy)

    args.revision = subprocess.check_output(
        ["git", "-C", str(args.repo), "rev-parse", "--verify", "--end-of-options", f"{args.revision}^{{commit}}"],
        text=True,
    ).strip()
    source = args.revision if args.subdir == "." else f"{args.revision}:{args.subdir}"
    sdk = args.pack / "starter/rc_sdk"
    with tempfile.TemporaryDirectory(prefix="rc-mac-policy-") as stage:
        folder = Path(stage)
        participant = folder / "source"
        archive = folder / "policy.tar"
        subprocess.run(["git", "-C", str(args.repo), "archive", "--output", str(archive), source], check=True)
        with tarfile.open(archive) as stream:
            stream.extractall(participant, filter="data")
        port_file = folder / "port.json"
        command = [sys.executable, "-m", "evaluation.native_practice", "--serve-policy",
                   str(participant), str(sdk), str(args.weights), str(port_file)]
        with (args.output / "policy.log").open("w") as log, subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        ) as process:
            try:
                deadline = time.monotonic() + 30
                while not port_file.is_file() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not port_file.is_file():
                    raise RuntimeError(f"Policy server did not start. Read {args.output / 'policy.log'}")
                port = json.loads(port_file.read_text())
                return run_endpoints(args, f"http://127.0.0.1:{port}")
            finally:
                if process.poll() is None:
                    process.terminate()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) in (5, 6) and argv[0] == "--serve-policy":
        serve_policy(*(Path(value) for value in argv[1:5]), port=int(argv[5]) if len(argv) == 6 else 0)
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).expanduser().resolve(), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=lambda value: Path(value).expanduser().resolve())
    source.add_argument("--policy", type=engine_url, help="Use an existing loopback policy inside the practice sandbox.")
    parser.add_argument("--weights", type=lambda value: Path(value).expanduser().resolve())
    parser.add_argument("--revision", required=True)
    parser.add_argument("--weights-revision")
    parser.add_argument("--subdir", default=".")
    parser.add_argument("--label", required=True)
    parser.add_argument("--execution", help="Simulator and policy location for an existing endpoint.")
    parser.add_argument("--runtime-image", help="Pinned image digest used by an existing policy endpoint.")
    parser.add_argument("--engine", type=engine_url, default="http://127.0.0.1:18091")
    parser.add_argument("--tasks", type=lambda value: value.split(","), default=TASKS)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--room")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--images-every", type=int, default=16)
    args = parser.parse_args(argv)
    if not args.tasks or set(args.tasks) - set(TASKS.split(",")) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Choose distinct public task IDs.")
    if args.max_steps is not None and not 1 <= args.max_steps <= 1200:
        parser.error("The maximum step count must be from 1 to 1,200.")
    if args.images_every < 0 or (args.weights and not args.weights.is_dir()) or not (args.pack / "PUBLISHED_FROM").is_file():
        parser.error("Supply a valid participant pack, weights directory and nonnegative image interval.")
    if args.repo:
        if not args.weights or args.execution or args.runtime_image:
            parser.error("A local repository needs --weights. Its execution provenance comes from this host.")
        args.execution = "Mac native · public engine" if sys.platform == "darwin" else "Native · public engine"
    elif not args.execution or not args.weights_revision:
        parser.error("An existing endpoint needs --execution and --weights-revision.")
    # Keep stdout available to the benchmark worker for the completed JSON report.
    locks = (ROOT / ".local/native-practice") if args.repo else args.output.parent
    locks.mkdir(parents=True, exist_ok=True)
    port = urlsplit(args.engine).port or 80
    with redirect_stdout(sys.stderr), (locks / f"engine-{port}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A native practice run already owns engine port {port}.")
        status = run(args)
    print((args.output / "report.json").read_text(), end="")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
