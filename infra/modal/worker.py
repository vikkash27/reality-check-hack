"""Runs inside one Modal Sandbox. Only compact metrics and logs go to stdout."""
import base64
from contextlib import ExitStack
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request

TASK = "bolt_to_tray"
SEED = 0
POLICY_PYTHON = "/opt/venv/bin/python"
SCRATCH = Path("/scratch")
ENGINE_PATH = "/pilot/engine:/opt/engine-deps"


def request(port, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=25) as response:
        return json.load(response)


def wait_ready(port, process):
    started = time.monotonic()
    while time.monotonic() - started < 90:
        if process.poll() is not None:
            raise RuntimeError(f"service {port} exited {process.returncode}")
        try:
            ready = request(port, "readyz")
        except urllib.error.URLError:
            time.sleep(0.2)
            continue
        if ready.get("ready"):
            return ready, round(time.monotonic() - started, 3)
        if ready.get("error"):
            raise RuntimeError(str(ready["error"]))
        time.sleep(0.2)
    raise TimeoutError(f"/readyz on {port} timed out")


def gpu_query(fields):
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                    "--format=csv,noheader,nounits"], text=True, timeout=10).strip()


def sample_memory(stop, peaks):
    # RSS is the whole process namespace, and can double count shared pages.
    while not stop.is_set():
        rss = 0
        for entry in Path("/proc").glob("[0-9]*/status"):
            try:
                lines = entry.read_text().splitlines()
                rss += next((int(line.split()[1]) for line in lines if line.startswith("VmRSS:")), 0)
            except OSError:
                continue
        peaks["summed_rss_kib"] = max(peaks.get("summed_rss_kib", 0), rss)
        try:
            used = int(gpu_query("memory.used"))
            peaks["device_used_mib"] = max(peaks.get("device_used_mib", 0), used)
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
        stop.wait(1)


def service(stack, name, argv, env, **kwargs):
    log = stack.enter_context((SCRATCH / (name + ".log")).open("w"))
    proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, **kwargs)

    def stop():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    stack.callback(stop)
    return proc


def egl_identity():
    from mujoco.egl import GLContext
    from OpenGL import GL
    context = GLContext(64, 48)
    try:
        context.make_current()
        vendor = GL.glGetString(GL.GL_VENDOR).decode()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        if "NVIDIA" not in vendor:
            raise RuntimeError(f"Unexpected GL vendor {vendor}: {renderer}")
        print(json.dumps({"vendor": vendor, "renderer": renderer}))
    finally:
        context.free()


def reset_probe():
    from PIL import Image
    start = time.monotonic()
    obs = request(8090, "reset", {"task_id": TASK, "seed": SEED})["observation"]
    images = {}
    for group in ("images", "goal"):
        images[group] = {}
        for role in ("wrist", "left", "right"):
            data = base64.b64decode(obs[group][role], validate=True)
            with Image.open(io.BytesIO(data)) as frame:
                frame.load()
                if frame.format != "JPEG" or frame.size != (640, 360) or frame.mode != "RGB":
                    raise ValueError(f"Invalid {group}/{role} frame")
            images[group][role] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return {"images": images, "seconds": round(time.monotonic() - start, 3)}


def run(mode, result):
    SCRATCH.mkdir(exist_ok=True)
    (SCRATCH / "nvidia-egl.json").write_text(json.dumps(
        {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}))
    result.update(task=TASK, seed=SEED, arch=platform.machine(), python=sys.version, mode=mode)
    result["gpu_name_driver_total_mib"] = gpu_query("name,driver_version,memory.total")
    print("GPU", result["gpu_name_driver_total_mib"], flush=True)
    engine_env = {**os.environ, "PYTHONPATH": ENGINE_PATH}
    try:
        ctypes.CDLL("libEGL_nvidia.so.0")
        result["egl_libraries"] = "host"
    except OSError as exc:
        result["host_egl_loader_error"] = str(exc)
        if gpu_query("driver_version") == "610.57.04":
            libs = "/opt/pilot-graphics/usr/lib/x86_64-linux-gnu"
            engine_env["LD_LIBRARY_PATH"] = libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")
            result["egl_libraries"] = "driver-matched 610.57.04 userspace overlay"

    peaks = {}
    result["sampled_peaks"] = peaks
    stop = threading.Event()
    monitor = threading.Thread(target=sample_memory, args=(stop, peaks), daemon=True)
    monitor.start()
    try:
        with ExitStack() as stack:
            if mode == "practice":
                result["policy_status"] = "starting"
                # The runtime runs with its submission UID; engine and runner are sibling processes.
                for name in ("tmp", "home", "hf", "xdg", "pycache"):
                    directory = SCRATCH / name
                    directory.mkdir(exist_ok=True)
                    directory.chmod(0o777)
                SCRATCH.chmod(0o1777)
                policy = service(stack, "policy", [POLICY_PYTHON, "-I", "-m", "rc_runtime"],
                                 os.environ.copy(), cwd="/submission", user=10001, group=10001)
                try:
                    result["policy_ready"], result["policy_start_to_ready_s"] = wait_ready(8080, policy)
                    result["policy_status"] = "ready"
                except Exception:
                    result["policy_status"] = "failed"
                    result["policy_error"] = traceback.format_exc()
            engine = service(stack, "engine", [sys.executable, "-m", "rc_engine", "--tasks", TASK], engine_env)
            result["engine_ready"], result["engine_start_to_ready_s"] = wait_ready(8090, engine)
            result["egl"] = json.loads(subprocess.check_output(
                [sys.executable, __file__, "egl"], env=engine_env, text=True, timeout=20))
            result["render_probe"] = json.loads(subprocess.check_output(
                [sys.executable, __file__, "reset"], env=engine_env, text=True, timeout=40))
            print("EGL", result["egl"], flush=True)
            if result.get("policy_status") == "ready":
                runner = [POLICY_PYTHON, "-m", "rc_runner.practice", "--tasks", TASK, "--seeds", str(SEED),
                          "--judged", "--scenario-seconds", "60", "--max-steps", "1200"]
                start = time.monotonic()
                completed = subprocess.run(runner, env={**os.environ, "PYTHONPATH": "/pilot/runner:/pilot/checks/rc_checks"},
                                           capture_output=True, text=True, timeout=350)
                result.update(runner_elapsed_s=round(time.monotonic() - start, 3), runner_argv=runner,
                              runner_exit=completed.returncode)
                print("RUNNER STDERR\n" + completed.stderr + "RUNNER STDOUT\n" + completed.stdout, flush=True)
                completed.check_returncode()
                report = json.loads(completed.stdout)
                result["runner"] = report
                episodes = report["episodes"]
                if (len(episodes) != 1 or episodes[0]["failure_code"] or episodes[0]["act"]["calls"] < 1
                        or episodes[0]["task"] != TASK or episodes[0]["seed"] != SEED):
                    raise RuntimeError("Runner did not complete the requested case cleanly")
                result["status"] = "hold_plumbing_complete"
            else:
                result["status"] = "engine_probe_complete"
    finally:
        stop.set()
        monitor.join(12)
        for name in ("policy", "engine"):
            path = SCRATCH / (name + ".log")
            if path.exists():
                print(name.upper() + " LOG\n" + path.read_text(errors="replace")[-3500:], flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "egl":
        egl_identity()
    elif mode == "reset":
        print(json.dumps(reset_probe()))
    else:
        start = time.monotonic()
        result = {"status": "failed"}
        try:
            run(mode, result)
        except Exception:
            result["error"] = traceback.format_exc()
        result["worker_wall_s"] = round(time.monotonic() - start, 3)
        print("RESULT " + json.dumps(result), flush=True)
        raise SystemExit(0 if result["status"] == "hold_plumbing_complete" else 2)
