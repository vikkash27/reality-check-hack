"""Replay the unchanged public HTTP prefix using the frozen head and the Mac KinoVAE."""

import argparse
import gzip
import json
import os
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from rc_sdk.server import PolicyServer

from .head import digest
from .online import LearnedWasherPolicy
from .portable import WEIGHT_SHA, Encoder


def check(root, source):
    from transfer_dispatch.policy import TransferDispatchPolicy

    from .controller import install
    from .head import load_picker

    class OnlineMac(LearnedWasherPolicy):
        def load(self):
            TransferDispatchPolicy.load(self)
            meta = json.loads((root / "frozen.json").read_text())
            config = Path(os.environ["RC_WEIGHTS_DIR"])
            if digest(config / "calibration.npz") != meta["calibration_sha256"]:
                raise ValueError("calibration mismatch")
            self.encoder = Encoder(root / "native", source)
            readout, self.info = load_picker(root, "flux", self.embedding)
            self.observed = []

            def select(sample):
                delta = readout(sample)
                self.observed.append(dict(frame=sample["sha256"], delta=delta.tolist()))
                return delta

            install(self, select)

        def embedding(self, sample):
            path = root / "maps" / (sample["sha256"] + ".npy")
            if path.exists():
                raise ValueError("expected a new frame at the HTTP boundary")
            result = self.encoder.batch([sample["jpeg"]])[0]
            with path.open("xb") as f:
                np.save(f, result, allow_pickle=False)
            return result

    import torch
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    policy = OnlineMac()
    start = time.monotonic()
    server = PolicyServer(0, policy)
    server.start_load()
    server._load_thread.join(120)
    if not server.ready.is_set():
        raise RuntimeError("model startup failed") from server.load_error
    startup = time.monotonic() - start
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    elapsed = []
    early_errors = []
    try:
        with gzip.open(root / "online-replay.jsonl.gz", "rt") as stream:
            rows = [json.loads(line) for line in stream]
        for i, row in enumerate(rows):
            packet = row["packet"]
            request = Request(
                f"http://127.0.0.1:{server.server_port}/act",
                data=json.dumps(packet).encode(),
                headers={"Content-Type": "application/json"},
            )
            tick = time.monotonic()
            with urlopen(request, timeout=90) as response:
                answer = json.load(response)
                assert (
                    answer["step"] == packet["step"]
                    and answer["episode_id"] == packet["episode_id"]
                )
                assert response.headers["X-RC-Step"] == str(packet["step"])
                action = answer["action"]["actions"][0]
            elapsed.append(time.monotonic() - tick)
            if i < len(rows) - 1:
                early_errors.append(
                    float(
                        np.max(
                            np.abs(
                                np.array(action["values"])
                                - row["classical"]["actions"][0]["values"]
                            )
                        )
                    )
                )
        result = dict(
            device="Apple M4 Pro, MPS",
            head=policy.info,
            weights_sha256=WEIGHT_SHA,
            online=policy.observed,
            step=packet["step"],
            actions=len(rows),
            startup_s=startup,
            act_s=sum(elapsed),
            release_act_s=elapsed[-1],
            max_prefix_first_row_error_rad=max(early_errors),
            proposed_row=[*action["values"], action["gripper"]],
            reference_row=[
                *row["classical"]["actions"][0]["values"],
                row["classical"]["actions"][0]["gripper"],
            ],
        )
        (root / "http.json").write_text(json.dumps(result, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    check(a.root, a.source)
