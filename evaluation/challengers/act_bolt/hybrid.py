"""Private GPU inference for the frozen FLUX-visual ACT and local paired physics."""

import argparse
import hashlib
import http.client
import json
import math
import os
import ssl
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from .run import HERE, PANEL, trial

GUARD = "e2fa168b232ea8c2d6fd2c94547f96cfd9a9cc3d"
ARMS = ("hybrid-normal", "hybrid-zero", "hybrid-mean")


def bridge_config():
    path = Path(os.environ["HYBRID_CREDENTIAL_FILE"])
    if path.stat().st_mode & 0o077:
        raise PermissionError("Bridge credentials require mode 0600")
    cfg = json.loads(path.read_bytes())
    if cfg["model_sha256"] != os.environ["HYBRID_EXPECTED_SHA"]:
        raise ValueError("Unexpected selected GPU model")
    return cfg


class RemotePickup:
    def __init__(self, variant):
        cfg = bridge_config()
        endpoint = urlsplit(cfg["url"])
        if (
            endpoint.scheme != "https"
            or not endpoint.hostname
            or endpoint.username
            or endpoint.query
        ):
            raise ValueError("Expected a TLS inference origin")
        self.host = endpoint.hostname
        self.port = endpoint.port
        self.path = endpoint.path.rstrip("/")
        if not self.path.endswith("/act"):
            self.path += "/act"
        self.headers = {
            "Authorization": "Bearer " + cfg["token"],
            "Content-Type": "application/json",
        }
        self.model_sha = cfg["model_sha256"]
        self.variant = variant
        self.connection = None
        self.last_timing = None

    def act(self, obs):
        # Send only actual current visual/proprioceptive model inputs.
        start = time.monotonic()
        payload = json.dumps(
            {
                "images": obs["images"],
                "proprio": {
                    "joint_pos": obs["proprio"]["joint_pos"],
                    "gripper": obs["proprio"]["gripper"],
                },
                "variant": self.variant,
            },
            separators=(",", ":"),
        ).encode()
        # The remote operation is stateless. Retry a lost response once before
        # applying any row or advancing any local controller/physics state.
        for attempt in range(2):
            if self.connection is None:
                self.connection = http.client.HTTPSConnection(
                    self.host,
                    self.port,
                    timeout=120,
                    context=ssl.create_default_context(),
                )
            try:
                self.connection.request("POST", self.path, payload, self.headers)
                response = self.connection.getresponse()
                data = response.read()
                if response.status != 200:
                    if response.status in (502, 503, 504) and not attempt:
                        self.close()
                        continue
                    raise RuntimeError(
                        f"GPU participant returned HTTP {response.status}"
                    )
                break
            except (TimeoutError, ConnectionError, http.client.RemoteDisconnected):
                self.close()
                if attempt:
                    raise
        elapsed = time.monotonic() - start
        reply = json.loads(data)
        elapsed_gpu = float(reply["inference_s"])
        if (
            reply["model_sha256"] != self.model_sha
            or not math.isfinite(elapsed_gpu)
            or elapsed_gpu < 0
        ):
            raise ValueError("Unexpected GPU participant identity/timing")
        action = reply["action"]
        if action["type"] != "action_chunk" or len(action["actions"]) != 4:
            raise ValueError("GPU participant must provide four native action rows")
        self.last_timing = {
            "round_trip_s": elapsed,
            "gpu_inference_s": elapsed_gpu,
            "server_queue_s": float(reply.get("queue_s", 0)),
            "retries": attempt,
        }
        return action

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def controller(arm):
    from parameters import load_parameters

    from .participant import PickupAndTransport

    p = PickupAndTransport()
    remote = RemotePickup(arm.split("-")[1])
    p.configure(remote, load_parameters().goal_arm_q)
    p.close = remote.close
    return p


def run_panel(dest, public_smoke, workers, variants, resume):
    from .compare import read_case
    from .replay import public_cases

    cfg = bridge_config()
    expected = subprocess.check_output(
        ["git", "show", f"{GUARD}:evaluation/challengers/act_bolt/participant.py"]
    )
    if expected != (HERE / "participant.py").read_bytes():
        raise ValueError("Guard implementation differs from frozen ACT arm")
    cases = public_cases() if public_smoke else PANEL["cases"]
    if not public_smoke and variants != ["normal"]:
        raise ValueError("Ablations are restricted to the public controls")
    dest.mkdir(parents=True, exist_ok=resume)
    meta = {
        "model_sha256": cfg["model_sha256"],
        "guard": GUARD,
        "cases": cases,
        "variants": variants,
        "engine": PANEL["pack"],
        "safety": os.environ["RC_SAFETY_STOP"],
        "panel_sha256": hashlib.sha256((HERE / "panel.json").read_bytes()).hexdigest(),
        "wire": "three live JPEGs plus six joint positions and gripper to private GPU; all other policy logic local",
    }
    freeze = dest / "freeze.json"
    if freeze.exists():
        if json.loads(freeze.read_bytes()) != meta:
            raise ValueError("Cannot resume a different evaluation")
    else:
        freeze.write_text(json.dumps(meta, indent=2) + "\n")
    jobs = [(case, "hybrid-" + v, dest) for case in cases for v in variants]
    pending = []
    for case, arm, folder in jobs:
        if (folder / f"{case['seed']}-{arm}.json").exists():
            read_case(folder, case["seed"], case["room"], arm)
        else:
            pending.append((case, arm, folder))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(trial, pending))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--public-smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--variants", choices=("normal", "zero", "mean"), nargs="+", default=["normal"]
    )
    run_panel(**vars(p.parse_args()))
