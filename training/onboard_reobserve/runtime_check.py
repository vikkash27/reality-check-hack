"""Replay public requests through the pinned amd64 participant server; never expose reference actions."""
import argparse
import gzip
from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"


def worker():
    import numpy as np
    root = "/submission"
    runtime = [sys.executable, "-I", "-m", "rc_runtime", "--submission", root]
    subprocess.run([*runtime, "--selfcheck"], check=True, timeout=60)
    output = subprocess.check_output([sys.executable, "-I", root + "/scripts/selftest.py",
                                      "--weights", "/weights"], text=True, timeout=90)
    print(output, flush=True)
    assert output.strip().endswith("ALL PASS")
    started = monotonic()
    with subprocess.Popen([*runtime, "--host", "127.0.0.1"], cwd="/scratch",
                          stdout=subprocess.DEVNULL) as proc:
        try:
            client = HTTPConnection("127.0.0.1", 8080, timeout=10)
            while monotonic() - started < 60 and proc.poll() is None:
                try:
                    client.request("GET", "/readyz")
                    if json.loads(client.getresponse().read()).get("ready"):
                        break
                except OSError:
                    client.close()
                sleep(.05)
            else:
                raise RuntimeError("Readiness deadline")
            ready = monotonic() - started
            durations, deltas, shape_mismatches = [], [], 0
            with gzip.open("/audit/episode.jsonl.gz", "rt") as stream:
                for line in stream:
                    obs, expected = json.loads(line)
                    t = monotonic()
                    client.request("POST", "/act", json.dumps(obs), {"Content-Type": "application/json"})
                    response = client.getresponse()
                    actual = json.loads(response.read())
                    durations.append(monotonic() - t)
                    assert response.status == 200 and actual["step"] == obs["step"]
                    assert response.getheader("X-RC-Episode-Id") == actual["episode_id"] == obs["episode_id"]
                    assert int(response.getheader("X-RC-Step")) == obs["step"]
                    def rows(action):
                        return np.asarray([[*c["values"], c["gripper"]]
                                           for c in action.get("actions", [action])])
                    a, b = rows(actual["action"]), rows(expected)
                    if a.shape == b.shape:
                        deltas.append(float(np.max(np.abs(a - b))))
                    else:
                        shape_mismatches += 1
            status = Path(f"/proc/{proc.pid}/status").read_text().splitlines()
            mem = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in status)
                   if k in ("VmHWM", "VmRSS")}
            print("MEASURED " + json.dumps(dict(calls=len(durations), ready_s=ready,
                  http_s=sum(durations), http_p95_s=float(np.percentile(durations, 95)),
                  shape_mismatches=shape_mismatches, max_abs_command_error=max(deltas),
                  participant_memory_kib=mem)))
            if shape_mismatches or max(deltas) > 1e-6:
                raise ValueError("Runtime commands diverged from the frozen episode")
        finally:
            proc.terminate()


def launch(root, tape, out):
    import modal
    image = (modal.Image.from_registry(IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"])
             .add_local_dir(root / "student", "/submission", ignore=["**/__pycache__/**"])
             .add_local_dir(root / "weights", "/weights")
             .add_local_file(tape, "/audit/episode.jsonl.gz")
             .add_local_file(Path(__file__).resolve(), "/audit/check.py"))
    with modal.App("rc-dex10-onboard-reobserve-578ec6e").run(environment_name="main") as app:
        started = monotonic()
        sb = modal.Sandbox.create("/usr/bin/setpriv", "--reuid=10001", "--regid=10001", "--clear-groups",
                                  "/opt/venv/bin/python", "-I", "-u", "/audit/check.py", "worker",
                                  app=app, image=image, block_network=True, timeout=240,
                                  cpu=2, memory=4096, workdir="/scratch")
        try:
            stdout = sb.stdout.read()
            sb.wait()
            stderr = sb.stderr.read()
            receipt = dict(image=IMAGE, app=app.app_id, sandbox=sb.object_id, elapsed_s=monotonic()-started,
                           cpu=2, memory_mib=4096, gpu=None, block_network=True, status=sb.returncode)
            out.write_text(json.dumps(receipt) + "\n" + stdout + "\n" + stderr)
            print(json.dumps(receipt), stdout[-1800:], stderr[-1800:])
            if sb.returncode:
                raise RuntimeError("Offline participant check failed")
        finally:
            sb.terminate()


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        worker()
    else:
        p = argparse.ArgumentParser()
        for arg in ("root", "tape", "out"):
            p.add_argument(arg, type=Path)
        args = p.parse_args()
        launch(args.root, args.tape, args.out)
