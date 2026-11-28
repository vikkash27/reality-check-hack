"""Collect evidence around the unmodified organiser self-test and HTTP practice CLI."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, "/pilot")
sys.path.insert(0, "/pilot/runner")
from rc_runner.journal import expand_state, state_chain_digest
from worker import (
    ENGINE_PATH,
    POLICY_PYTHON,
    SCRATCH,
    gpu_query,
    sample_memory,
    service,
    wait_ready,
)


def emit(label, data):
    print(label, json.dumps(data, allow_nan=False), flush=True)


def encoded(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def files(root):
    return {
        p.relative_to(root).as_posix(): digest(p.read_bytes())
        for p in sorted(Path(root).rglob("*"))
        if p.is_file()
    }


def journal_summary(path):
    actions = hashlib.sha256()
    hashes = []
    episodes = {}
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row["type"]
            if kind == "reset":
                reset = row["response"]
                obs = reset["observation"]
                episodes["reset"] = {
                    "episode_id": reset["episode_id"],
                    "step": reset["step"],
                    "physics_sha256": digest(
                        encoded(expand_state(reset["simulator_state"]))
                    ),
                    "observation": {
                        k: obs[k]
                        for k in (
                            "instruction",
                            "task_id",
                            "step",
                            "proprio",
                            "image_digests",
                            "goal_digests",
                        )
                    },
                }
            elif kind in ("episode_start", "episode_end"):
                episodes[kind] = row
            elif kind == "step":
                actions.update(encoded([row["step"], row["applied"], row["action"]]))
                hashes.extend(row["substep_hashes"])
                episodes["last_engine_state_hash"] = row["state_hash"]
    chain = state_chain_digest(hashes)
    assert chain == episodes["episode_end"]["state_chain_digest"]
    assert len(hashes) == episodes["episode_end"]["steps"]
    return {
        **episodes,
        "action_log_sha256": actions.hexdigest(),
        "substeps": len(hashes),
        "journal_sha256": digest(path.read_bytes()),
        "journal_bytes": path.stat().st_size,
    }


def run(task):
    emit(
        "allocated",
        {
            "time": time.time(),
            "gpu": gpu_query("name,uuid,driver_version,memory.total"),
        },
    )
    assert platform.system() == "Linux" and platform.machine() == "x86_64"
    SCRATCH.mkdir(exist_ok=True)
    SCRATCH.chmod(0o1777)
    for name in ("tmp", "home", "hf", "xdg", "pycache", "cuda"):
        directory = SCRATCH / name
        directory.mkdir(exist_ok=True)
        directory.chmod(0o777)
    (SCRATCH / "nvidia-egl.json").write_text(
        json.dumps(
            {
                "file_format_version": "1.0.0",
                "ICD": {"library_path": "libEGL_nvidia.so.0"},
            }
        )
    )
    inputs = {"submission": files("/submission"), "weights": files("/weights")}
    expected = json.loads(Path("/gate/inputs.json").read_text())
    assert inputs == expected, "Mounted artifact hashes differ from frozen export"
    identity = {k: digest(encoded(v)) for k, v in inputs.items()}
    emit(
        "identity",
        {
            **identity,
            "os": platform.system(),
            "arch": platform.machine(),
            "python": sys.version,
            "manifest": json.loads(Path("/submission/manifest.json").read_text()),
            "gpu_driver_mib": gpu_query("name,driver_version,memory.total"),
        },
    )

    policy_env = {
        **os.environ,
        "RC_WEIGHTS_DIR": "/weights",
        "TMPDIR": "/scratch/tmp",
        "HOME": "/scratch/home",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    uid = {"user": 10001, "group": 10001, "extra_groups": []}
    argv = [POLICY_PYTHON, "-I", "scripts/selftest.py", "--weights", "/weights"]
    check = subprocess.run(
        argv,
        check=False,
        cwd="/submission",
        env=policy_env,
        **uid,
        text=True,
        capture_output=True,
        timeout=120,
    )
    emit(
        "selftest",
        {
            "argv": argv,
            "stdout": check.stdout,
            "stderr": check.stderr,
            "exit": check.returncode,
        },
    )
    check.check_returncode()
    assert check.stdout.rstrip().endswith("ALL PASS")

    engine_env = {
        **os.environ,
        "PYTHONPATH": ENGINE_PATH,
        "CUDA_CACHE_PATH": "/tmp/engine-cuda",
    }
    egl = subprocess.check_output(
        [sys.executable, "/pilot/worker.py", "egl"], env=engine_env, text=True
    )
    emit("egl", json.loads(egl))
    # The release expects the entire scratch mount to belong to its runtime user.
    for path in [SCRATCH, *SCRATCH.rglob("*")]:
        os.chown(path, 10001, 10001, follow_symlinks=False)
    peaks = {}
    stop = threading.Event()
    monitor = threading.Thread(
        target=sample_memory, args=(stop, peaks, True), daemon=True
    )
    monitor.start()
    try:
        with ExitStack() as stack:
            proc = service(
                stack,
                "policy",
                [POLICY_PYTHON, "-I", "-m", "rc_runtime"],
                policy_env,
                cwd="/submission",
                **uid,
            )
            ready, ready_s = wait_ready(8080, proc)
            emit("runtime", {"ready": ready, "start_to_ready_s": ready_s, "uid": 10001})
            proc = service(
                stack,
                "engine",
                [sys.executable, "-m", "rc_engine", "--tasks", task],
                engine_env,
            )
            ready, ready_s = wait_ready(8090, proc)
            emit("engine", {"ready": ready, "start_to_ready_s": ready_s})
            argv = [
                POLICY_PYTHON,
                "-m",
                "rc_runner.practice",
                "--tasks",
                task,
                "--seeds",
                "872410-872413",
                "--judged",
                "--scenario-seconds",
                "60",
                "--max-steps",
                "1200",
                "--journal-dir",
                "/scratch/journals",
            ]
            emit("evaluation_start", time.time())
            t0 = time.monotonic()
            result = subprocess.run(
                argv,
                check=False,
                env={
                    **os.environ,
                    "PYTHONPATH": "/pilot/runner:/pilot/checks/rc_checks",
                },
                capture_output=True,
                text=True,
                timeout=630,
            )
            emit("evaluation_end", time.time())
            emit(
                "runner",
                {
                    "argv": argv,
                    "report": json.loads(result.stdout) if result.stdout else None,
                    "stderr": result.stderr,
                    "exit": result.returncode,
                    "wall_s": time.monotonic() - t0,
                },
            )
            for journal in (SCRATCH / "journals").glob("episode-*.jsonl"):
                emit("journal", journal_summary(journal))
            result.check_returncode()
    finally:
        stop.set()
        monitor.join(12)
        emit("peaks", peaks)
        for name in ("policy", "engine"):
            log = SCRATCH / (name + ".log")
            if log.exists():
                emit(name + "_log_tail", log.read_text(errors="replace")[-1200:])


if __name__ == "__main__":
    run(sys.argv[1])
