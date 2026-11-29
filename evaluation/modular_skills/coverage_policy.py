"""Local JSON transport for an entrant opened independently of the evaluator."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

RESPONSE_LIMIT = 2 * 1024 * 1024


def send(conn, value, limit):
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if len(payload) > limit:
        raise ValueError(f"JSON frame exceeds {limit} bytes")
    conn.sendall(struct.pack("!I", len(payload)) + payload)


def read_exact(conn, size):
    result = bytearray()
    while len(result) < size:
        chunk = conn.recv(size - len(result))
        if not chunk:
            raise EOFError("Policy process disconnected")
        result.extend(chunk)
    return result


def receive(conn, limit):
    length, = struct.unpack("!I", read_exact(conn, 4))
    if length > limit:
        raise ValueError(f"JSON frame exceeds {limit} bytes")
    return json.loads(read_exact(conn, length))


class PolicyProcess:
    def __init__(self, source, weights, entry_point, sdk_path, python, trace=False):
        self.conn, child = socket.socketpair()
        self.process = None
        self.logs = tempfile.TemporaryFile()
        self.trace = trace
        try:
            with child:
                env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT")
                       if key in os.environ}
                env.update(RC_WEIGHTS_DIR=str(weights), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                if trace:
                    env["RC_E_TRACE"] = "1"
                self.process = subprocess.Popen(
                    [str(python), "-IB", str(Path(__file__).resolve()), str(child.fileno()),
                     entry_point, str(sdk_path or "")],
                    cwd=source, env=env, pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL, stdout=self.logs, stderr=self.logs,
                )
            self.conn.settimeout(1800)
            state = receive(self.conn, RESPONSE_LIMIT)
            if state.get("ready") is not True:
                raise RuntimeError(f"Unexpected policy load response {state}")
            self.runtime = state["runtime"]
        except Exception as exc:
            self.close()
            raise RuntimeError(f"{exc}\n{self.log_tail}") from exc

    def act(self, packet, timeout):
        self.conn.settimeout(timeout)
        send(self.conn, packet, 16 * 1024 * 1024)
        return receive(self.conn, RESPONSE_LIMIT)

    def close(self):
        self.conn.close()
        if self.process is not None:
            try:
                self.process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        end = self.logs.seek(0, 2)
        if self.trace:
            self.logs.seek(max(0, end - 1024 * 1024))
            self.phase_trace = read_phase_trace(self.logs.read().decode(errors="replace"))
        self.logs.seek(max(0, end - 4096))
        self.log_tail = "\n".join(self.logs.read().decode(errors="replace").splitlines()[-20:])
        self.logs.close()


def read_phase_trace(log):
    events = []
    for line in log.splitlines():
        if not line.startswith("RC_PHASE "):
            continue
        try:
            event = json.loads(line.removeprefix("RC_PHASE "))
        except (json.JSONDecodeError, ValueError):
            continue
        if (isinstance(event, dict) and type(event.get("step")) is int
                and 0 <= event["step"] <= 1200 and isinstance(event.get("phase"), str)
                and (not events or event["step"] >= events[-1]["step"])):
            events.append(event)
    return events


def main():
    fd, entry_point, sdk_path = sys.argv[1:]
    sys.path.insert(0, str(Path.cwd()))
    if sdk_path:
        sys.path.insert(0, sdk_path)
    module, name = entry_point.split(":", 1)
    policy = getattr(importlib.import_module(module), name)()
    policy.load()
    try:
        import cv2
    except ImportError:
        pass
    else:
        cv2.setNumThreads(1)
    import platform
    from importlib.metadata import PackageNotFoundError, version

    runtime = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "opencv-python", "opencv-python-headless", "opencv-contrib-python-headless", "onnxruntime", "onnxruntime-gpu"):
        try:
            runtime[name] = version(name)
        except PackageNotFoundError:
            continue
    with socket.socket(fileno=int(fd)) as conn:
        send(conn, {"ready": True, "runtime": runtime}, RESPONSE_LIMIT)
        while True:
            try:
                packet = receive(conn, 16 * 1024 * 1024)
            except EOFError:
                return
            send(conn, policy.act(packet), RESPONSE_LIMIT)


if __name__ == "__main__":
    main()
