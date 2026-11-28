"""Local control room for one dedicated public MuJoCo engine. Run as a module."""
from __future__ import annotations

import argparse
import errno
import json
import mimetypes
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from evaluation.bench_server import BenchHandler, engine_url, unique_fields
from evaluation.kazy_release import CODE, MODEL
from evaluation.playground_recordings import Recordings
from evaluation.stress_suite import PUBLIC_TASKS, ROOMS, load_suite

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "evaluation/playground_ui"
ASSETS = ROOT / "evaluation/bench_site/assets"
STATIC = {"/": UI / "index.html", "/recordings": UI / "recordings.html", "/recordings.js": UI / "recordings.js",
          "/playground.css": UI / "playground.css", "/playground.js": UI / "playground.js",
          **{f"/assets/{name}": ASSETS / name for name in ("plex-regular.ttf", "plex-semibold.ttf", "favicon.svg")}}
FAULTS = {"none", "open_gripper", "half_motion"}


def rpc(origin, path, payload=None, timeout=45):
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    try:
        with urlopen(Request(origin + path, data=body, headers={"Content-Type": "application/json"}), timeout=timeout) as response:
            result = json.load(response)
            if path == "/act" and (result.get("episode_id") != payload["episode_id"]
                    or result.get("step") != payload["step"]
                    or response.headers.get("X-RC-Episode-Id") != payload["episode_id"]
                    or response.headers.get("X-RC-Step") != str(payload["step"])):
                raise OSError("Policy response did not echo this episode and step.")
            return result
    except HTTPError as exc:
        message = exc.read(4096).decode(errors="replace")
        raise OSError(f"{origin}{path} returned HTTP {exc.code}: {message}") from exc
    except (URLError, TimeoutError) as exc:
        raise OSError(f"Could not reach {origin}{path}: {exc}") from exc


def apply_fault(action, fault):
    if fault == "none":
        return action
    def changed(row):
        if fault == "open_gripper":
            return {**row, "gripper": 1.0}
        if fault == "half_motion":
            return {**row, "values": [x * 0.5 for x in row["values"]]}
        raise ValueError("Unknown policy fault.")
    if action["type"] == "action_chunk":
        return {**action, "actions": [changed(row) for row in action["actions"]]}
    return changed(action)


def manual_action(body, grip):
    mode = body.get("mode")
    values = [0.0] * 6
    if mode == "jog":
        joint, direction = body.get("joint"), body.get("direction")
        if type(joint) is not int or not 0 <= joint < 6 or type(direction) is not int or direction not in (-1, 1):
            raise ValueError("Jog requires joint 0–5 and direction −1 or +1.")
        values[joint] = direction * 0.025
    elif mode == "open":
        grip = 1.0
    elif mode == "close":
        grip = 0.0
    elif mode != "hold":
        raise ValueError("Unknown control mode.")
    return {"type": "joint_delta", "values": values, "gripper": grip}


class Playground:
    def __init__(self, engine, policy, recordings=ROOT / ".local/playground/data-v1"):
        self.engine = engine_url(engine)
        self.policy = engine_url(policy)
        if urlsplit(self.engine).port in {18090, 18091}:
            raise ValueError("Use the dedicated playground engine. Ports 18090 and 18091 are the shared benchmarks.")
        self.recordings = Recordings(recordings)
        self.lock = threading.Lock()
        self.frame = None
        self.tasks = []
        self.history = []

    def catalog(self):
        engine = rpc(self.engine, "/readyz", timeout=8)
        if not engine.get("ready") or engine.get("schema_version") != 3 or engine.get("scorer") != "engine-v2":
            raise OSError(f"Playground engine is warming up or incompatible: {engine.get('error', 'retry shortly')}")
        self.tasks = engine["tasks"]
        try:
            policy = rpc(self.policy, "/readyz", timeout=3)
            ready = policy.get("ready") and policy.get("schema_version") == 3 and policy.get("contract") == "v0"
        except OSError:
            ready = False
        cases = load_suite()["cases"]
        return {"tasks": self.tasks, "public_tasks": sorted(PUBLIC_TASKS), "rooms": sorted(ROOMS),
                "cases": cases, "policy_ready": bool(ready), "code": CODE, "weights": MODEL, "engine": engine}

    def reset(self, body):
        if not self.tasks:
            self.catalog()
        task, seed, room = body.get("task_id"), body.get("seed"), body.get("room")
        fault = body.get("fault", "none")
        if not isinstance(task, str) or task not in self.tasks or type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Select an available task and a seed from 0 to 4294967295.")
        if room is not None and (not isinstance(room, str) or room not in ROOMS):
            raise ValueError("Unknown room.")
        if not isinstance(fault, str) or fault not in FAULTS:
            raise ValueError("Unknown policy fault.")
        options = {"profile": "public", **({"room": room} if room else {})}
        # An uncertain reset might already have replaced the engine episode.
        self.frame = None
        self.frame = rpc(self.engine, "/reset", {"task_id": task, "seed": seed, "options": options,
                         "max_steps": 1200, "render_pose": True})
        self.case = {"task_id": task, "seed": seed, "room": room, "fault": fault}
        self.grip = 1.0
        self.history = []
        return self.state()

    def step(self, body):
        frame = self.frame
        if not frame:
            raise RuntimeError("Reset a case to start an episode.")
        if (body.get("episode_id") != frame["episode_id"] or type(body.get("step")) is not int
                or body["step"] != frame["step"]):
            raise RuntimeError("The case changed in another tab. Reload to see its current step.")
        if frame["done"]:
            raise RuntimeError("Episode complete. Reset the case to start again.")
        if body.get("mode") == "policy":
            obs = {**frame["observation"], "episode_id": frame["episode_id"]}
            action = apply_fault(rpc(self.policy, "/act", obs)["action"], self.case["fault"])
        else:
            action = manual_action(body, self.grip)
        try:
            self.frame = rpc(self.engine, "/step", {"episode_id": frame["episode_id"], "step": frame["step"],
                             "action": action, "render_pose": True})
        except OSError:
            self.frame = None
            raise
        info = self.frame["info"]
        rows = action["actions"] if action["type"] == "action_chunk" else [action]
        self.grip = rows[info["applied"] - 1]["gripper"]
        self.history.append({"step": frame["step"], "mode": body["mode"], "action": action,
                             "applied": info["applied"], "state_hash": info["state_hash"]})
        return self.state()

    def state(self):
        frame = self.frame
        if not frame:
            return None
        pose = frame.get("render_pose", {})
        snapshot = frame.get("simulator_state", {})
        parts = [{"body": body, "asset": data[0], "pose": pose["bodies"][body]} for body, data in pose.get("parts", {}).items()]
        fields = ("episode_id", "step", "done", "success", "score", "quality", "quality_limit", "doneness", "info")
        return {**{k: frame[k] for k in fields if k in frame}, **frame["observation"], "case": self.case,
                "room": snapshot.get("room_shown"), "parts": parts, "target": snapshot.get("target"),
                "gripper_target": self.grip, "last_command": self.history[-1] if self.history else None}

    def trace(self):
        if not self.frame:
            raise RuntimeError("Reset a case first.")
        return {"kind": "local_playground_trace_v1", "case": self.case, "episode_id": self.frame["episode_id"],
                "policy_code": CODE, "policy_weights": MODEL, "actions": self.history.copy(),
                "step": self.frame["step"], "score": self.frame.get("score"), "success": self.frame.get("success")}


class Handler(BaseHTTPRequestHandler):
    trusted_request = BenchHandler.trusted_request
    json_response = BenchHandler.json_response
    timeout = 10

    def __init__(self, *args, lab, **kwargs):
        self.lab = lab
        super().__init__(*args, **kwargs)

    def do_GET(self):
        if not self.trusted_request():
            return self.json_response(403, {"error": "Open the local playground URL."})
        path = urlsplit(self.path).path
        if path == "/api/health":
            return self.json_response(200, {"service": "reality-check-playground"})
        if path in STATIC:
            file = STATIC[path]
            data = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/recordings" or path.startswith("/api/recordings/"):
            return self.recording(path)
        endpoints = {"/api/catalog": self.lab.catalog, "/api/state": self.lab.state, "/api/trace": self.lab.trace}
        self.api(endpoints.get(path))

    def recording(self, path):
        parts = path.strip("/").split("/")
        recordings = self.lab.recordings
        try:
            if len(parts) == 2:
                return self.json_response(200, recordings.catalog())
            if len(parts) == 3:
                return self.json_response(200, recordings.labels(parts[2]))
            if len(parts) == 5:
                jpeg = recordings.jpeg(*parts[2:])
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("Cache-Control", "private, max-age=3600")
                self.end_headers()
                self.wfile.write(jpeg)
                return
        except (ValueError, OSError, KeyError):
            pass
        self.json_response(404, {"error": "Recording, frame or camera unavailable."})

    def do_POST(self):
        if not self.trusted_request(require_origin=True):
            return self.json_response(403, {"error": "Controls require the playground's local origin."})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2048 or self.headers.get_content_type() != "application/json":
                raise ValueError("Send a JSON object within 2048 bytes.")
            body = json.loads(self.rfile.read(length), object_pairs_hook=unique_fields)
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")
        except (ValueError, UnicodeError, RecursionError) as exc:
            return self.json_response(400, {"error": str(exc)})
        endpoints = {"/api/reset": self.lab.reset, "/api/step": self.lab.step}
        self.api(endpoints.get(self.path), body)

    def api(self, operation, *args):
        if not operation:
            return self.json_response(404, {"error": "Unknown endpoint."})
        try:
            with self.lab.lock:
                result = operation(*args)
        except ValueError as exc:
            return self.json_response(400, {"error": str(exc)})
        except RuntimeError as exc:
            return self.json_response(409, {"error": str(exc)})
        except OSError as exc:
            return self.json_response(503, {"error": str(exc)})
        self.json_response(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8771)
    parser.add_argument("--engine", default="http://127.0.0.1:18094")
    parser.add_argument("--policy", default="http://127.0.0.1:18095")
    parser.add_argument("--recordings", type=Path, default=ROOT / ".local/playground/data-v1")
    args = parser.parse_args()
    lab = Playground(args.engine, args.policy, args.recordings)
    address = f"http://127.0.0.1:{args.port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, lab=lab))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            try:
                already_serving = rpc(address, "/api/health", timeout=2) == {"service": "reality-check-playground"}
            except (OSError, ValueError):
                already_serving = False
            if already_serving:
                print(f"Robot playground is already running at {address}", flush=True)
                return
        raise
    with server:
        print(f"Robot playground: {address}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
