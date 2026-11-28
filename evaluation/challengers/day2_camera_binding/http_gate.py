"""Exercise the offline organiser HTTP runtime on one public and one authored episode."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import cv2

from .benchmark import ENGINE, PACK, simulate, tree
from .panel import scenarios


class HttpPolicy:
    def __init__(self, task_id, episode_id):
        self.task_id = task_id
        self.episode_id = episode_id
        self.connection = http.client.HTTPConnection("127.0.0.1", 8080, timeout=5)
        self.total = 0.

    def act(self, packet):
        start = monotonic()
        body = json.dumps(dict(packet, task_id=self.task_id, episode_id=self.episode_id))
        remaining = 60 - self.total
        if remaining <= 0:
            raise TimeoutError("60 s cumulative HTTP budget exhausted")
        self.connection.timeout = min(5, remaining)
        if self.connection.sock:
            self.connection.sock.settimeout(remaining)
        self.connection.request("POST", "/act", body, {"Content-Type": "application/json"})
        response = self.connection.getresponse()
        payload = response.read()
        self.total += monotonic() - start
        if response.status != 200 or self.total >= 60:
            raise RuntimeError(f"Act failed at step {packet['step']}: HTTP {response.status}, {self.total:.3f} s")
        result = json.loads(payload)
        expected = (self.episode_id, packet["step"])
        if ((result["episode_id"], result["step"]) != expected or
            (response.getheader("X-RC-Episode-Id"), response.getheader("X-RC-Step"))
                != (expected[0], str(expected[1]))):
            raise ValueError("Organiser runtime returned a mismatched response echo")
        return result["action"]

    def diagnostics(self):
        return {"stage": "runtime"}


def wait_ready(process):
    start = monotonic()
    while monotonic() - start < 30 and process.poll() is None:
        connection = http.client.HTTPConnection("127.0.0.1", 8080, timeout=1)
        try:
            connection.request("GET", "/readyz")
            response = connection.getresponse()
            ready = json.loads(response.read())
            if ready.get("ready") is True and ready.get("schema_version") == 3:
                return round(monotonic() - start, 4)
        except (ConnectionError, TimeoutError):
            pass
        finally:
            connection.close()
        sleep(.1)
    raise TimeoutError("Organiser runtime did not become ready")


def main():
    engine = Path(os.environ["RC_ENGINE_DIR"])
    if (engine.parent / "PUBLISHED_FROM").read_text().strip() != PACK or tree(engine) != ENGINE:
        raise ValueError("Unexpected engine package")
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Expected protective-stop enforcement")
    cv2.setNumThreads(1)
    scratch = Path("/scratch")
    os.chown(scratch, 10001, 10001)
    for name in ("tmp", "home", "hf", "xdg", "pycache"):
        directory = scratch / name
        directory.mkdir(exist_ok=True)
        os.chown(directory, 10001, 10001)
    environment = {**os.environ, "HOME": "/scratch/home", "TMPDIR": "/scratch/tmp",
                   "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    selections = (
        next(row for row in scenarios("fresh") if row[2] == "bolt_to_tray"),
        next(row for row in scenarios("portability") if row[:3] == (7144252, "workshop", "near")),
    )
    report = dict(participant=tree(Path("/submission")), weights=tree(Path("/weights")),
                  rc_budget_s=60, cases=[])
    for index, row in enumerate(selections):
        env = dict(environment)
        env.pop("PYTHONPATH", None)
        process = subprocess.Popen([sys.executable, "-I", "-m", "rc_runtime"], cwd="/submission",
                                   env=env, user=10001, group=10001, extra_groups=[],
                                   stdout=sys.stderr, stderr=sys.stderr)
        adapter = HttpPolicy(row[3] if isinstance(row[3], str) else "camera_binding", f"gate-{index}")
        try:
            ready_s = wait_ready(process)
            result = simulate(adapter, row, None)
            result["call_p95_ms_including_client"] = result.pop("native_p95_ms")
            result["act_calls"] = result.pop("native_calls")
            result["http_act_s_including_client"] = result.pop("native_act_s")
            result["http_act_s"] = round(adapter.total, 4)
            report["cases"].append(dict(result, start_to_ready_s=ready_s))
        finally:
            adapter.connection.close()
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
