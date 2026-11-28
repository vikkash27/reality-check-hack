"""Run the deployable participant once in its own local Python interpreter."""

import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


class LocalParticipant:
    def __init__(self):
        env = dict(
            os.environ,
            RC_WEIGHTS_DIR=os.environ["ACT_SNAPSHOT"],
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join(
                [os.environ["ACT_SOURCE"], os.environ["RC_SDK_DIR"]]
            ),
        )
        self.worker = subprocess.Popen(
            [os.environ["ACT_PYTHON"], "-u", str(Path(__file__).resolve())],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        if self.worker.stdout.readline().strip() != "ready":
            self.close()
            raise RuntimeError("Participant failed to start")

    def act(self, packet):
        self.worker.stdin.write(json.dumps(packet, separators=(",", ":")) + "\n")
        self.worker.stdin.flush()
        output = self.worker.stdout.readline()
        if not output:
            raise RuntimeError("Participant exited before replying")
        action, self.phase, target = json.loads(output)
        self.target = np.array(target)
        return action

    def diagnostics(self):
        return self.phase

    def close(self):
        self.worker.stdin.close()
        try:
            self.worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()
        self.worker.stdout.close()


def serve():
    # Preserve stdout as the JSON channel even if a library logs during load/inference.
    with redirect_stdout(sys.stderr):
        from evaluation.challengers.act_bolt.participant import PickupAndTransport

        policy = PickupAndTransport()
        policy.load()
    print("ready", flush=True)
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            action = policy.act(json.loads(line))
        print(
            json.dumps(
                [action, policy.diagnostics(), policy.target.tolist()], allow_nan=False
            ),
            flush=True,
        )


if __name__ == "__main__":
    serve()
