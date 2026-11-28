"""Stateless GPU pickup bridge solely for paired Mac simulator evaluation."""

import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

from .participant import Pickup
from .spec import RUN


def serve():
    selected = json.loads((RUN / "fit/selection.json").read_bytes())["best"]
    root = RUN / "fit" / f"step-{selected['step']:05d}"
    sha = selected["sha"]
    if json.loads((root / "export.json").read_bytes())["model_sha256"] != sha:
        raise ValueError("Winner mismatch")
    auth = "Bearer " + os.environ.pop("BRIDGE_TOKEN")
    net = Pickup(root)
    mean = torch.from_numpy(np.load(root / "train_mean.npy")).to("cuda")
    zeros = torch.zeros_like(mean)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            if self.path != "/act" or not hmac.compare_digest(
                self.headers.get("Authorization", ""), auth
            ):
                self.send_error(403)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 4 * 1024 * 1024:
                    raise ValueError("invalid packet size")
                packet = json.loads(self.rfile.read(size))
                variant = packet["variant"]
                begin = time.perf_counter()
                with lock, torch.inference_mode():
                    start = time.perf_counter()
                    if variant == "normal":
                        action = net.act(packet)
                    elif variant in ("zero", "mean"):
                        state = torch.tensor(
                            [
                                [
                                    *packet["proprio"]["joint_pos"],
                                    packet["proprio"]["gripper"],
                                ]
                            ],
                            dtype=torch.float32,
                        )
                        action = net.commands(
                            zeros if variant == "zero" else mean, state
                        )
                    else:
                        raise ValueError("unexpected variant")
                    elapsed = time.perf_counter() - start
                data = json.dumps(
                    {
                        "action": action,
                        "inference_s": elapsed,
                        "queue_s": start - begin,
                        "model_sha256": sha,
                    },
                    allow_nan=False,
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as e:
                self.send_error(400, type(e).__name__)
                raise

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
    print("READY", sha, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    serve()
