"""Local MuJoCo process for real-time inference against a private native FLUX worker."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import runner


class Remote:
    def __init__(self, _):
        self.goal = None

    def predict(self, packet):
        # The local process sends only the participant observation. Cached goals are
        # re-sent for reset and the goal-ablation probe, then keyed by their JPEG hashes.
        import hashlib

        goal_key = hashlib.sha256(
            "".join(packet["goal"][r] for r in ("wrist", "left", "right")).encode()
        ).hexdigest()
        obs = dict(packet)
        if goal_key == self.goal:
            obs.pop("goal")
        obs["goal_key"] = goal_key
        self.goal = goal_key
        print(json.dumps({"obs": obs}, separators=(",", ":")), flush=True)
        data = json.loads(sys.stdin.readline())
        out = np.asarray(data["action"], dtype=float)
        if out.shape != (6, 7) or not np.isfinite(out).all():
            raise ValueError("invalid native action")
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("dest", type=Path)
    p.add_argument("loader", type=Path)
    a = p.parse_args()
    runner.Student = Remote
    row = next(r for r in runner.cases("development") if r["seed"] == a.seed)
    runner.trial((row, "flux", a.dest, a.dest, a.loader))
