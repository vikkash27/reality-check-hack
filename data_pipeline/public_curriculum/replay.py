"""Replay the archived teacher commands, including failures, against the pinned stock pack."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine
from training.playground_fit_data import sha256

from .collect import make_env, verify
from .protocol import PACK, cases


def replay(root, prefix):
    eng = engine.load()
    if (
        eng.dir.parent / "PUBLISHED_FROM"
    ).read_text().strip() != PACK or os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Replay requires the pinned public pack and enforced safety")
    steps = 0
    count = 0
    for arm in ("train", "validation"):
        for case in cases(arm):
            if case["shard"] >= prefix:
                continue
            folder = root / "episodes" / f"{case['seed']}-{case['variant']}"
            ep = json.loads((folder / "episode.json").read_text())
            if not ep["steps"]:
                continue
            if sha256(folder / "trajectory.npz") != ep["trajectory_sha256"]:
                raise ValueError("Trajectory digest mismatch")
            env = make_env(eng, case)
            try:
                data = verify(eng, env, case, folder, ep)
            finally:
                env.close()
            shard = root / f"shard-{case['shard']:02}"
            for row in json.loads((folder / "windows.json").read_text()):
                t = row["frame"]
                path = shard / row["file"]
                if sha256(path) != row["sha256"]:
                    raise ValueError("Window digest mismatch")
                with np.load(path, allow_pickle=False) as window:
                    expected = data["action"][t : t + 16].astype("float32").tobytes()
                    if expected != window["action"].tobytes():
                        raise ValueError(f"Serialized label mismatch: {path.name}")
            steps += ep["steps"]
            count += 1
    return count, steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--shards", type=int, choices=range(1, 13), default=12)
    args = parser.parse_args()
    print("replayed episodes, control steps:", replay(args.root, args.shards))
