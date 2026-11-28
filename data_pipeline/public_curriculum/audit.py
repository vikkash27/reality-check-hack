"""Check image and label bytes against raw call-boundary journals in the release."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from training.playground_fit_data import frame_array, sha256

from .protocol import ROLES


def frame(path):
    with Image.open(path) as image:
        if image.format != "JPEG" or image.mode != "RGB" or image.size != (640, 360):
            raise ValueError(f"Unexpected wire frame {path}")
        return frame_array(image)[None]


def audit(root, release):
    ledger = json.loads((release / "manifest.json").read_text())
    groups = defaultdict(list)
    for row in ledger["windows"]:
        groups[(row["seed"], row["variant"])].append(row)
    counts = Counter()
    inputs = {}
    parent_splits = {}
    for (seed, variant), rows in groups.items():
        folder = root / "episodes" / f"{seed}-{variant}"
        ep = json.loads((folder / "episode.json").read_text())
        if not ep["success"] or not ep["replayed"] or ep["protective_stop"]:
            raise ValueError(f"Ineligible outcome: {folder.name}")
        if sha256(folder / "trajectory.npz") != ep["trajectory_sha256"]:
            raise ValueError("Trajectory digest mismatch")
        goals = {r: frame(folder / f"goal-{r}.jpg") for r in ROLES}
        with np.load(folder / "trajectory.npz", allow_pickle=False) as tr:
            targets = tr["target"]
            applied = tr["action"]
            requested = tr["requested"]
            if (
                np.diff(targets, axis=0).tobytes() != applied[:, :6].tobytes()
                or requested[:, 6].tobytes() != applied[:, 6].tobytes()
            ):
                raise ValueError("Applied command journal mismatch")
            action = applied.astype("float32")
            state = tr["state"].astype("float32")
        for row in rows:
            t = row["frame"]
            path = release / row["file"]
            if sha256(path) != row["sha256"]:
                raise ValueError(f"Window checksum mismatch: {path}")
            if row["split"] != parent_splits.setdefault(row["parent"], row["split"]):
                raise ValueError("Parent leaks across splits")
            with np.load(path, allow_pickle=False) as data:
                obs = hashlib.sha256()
                for r in ROLES:
                    start = frame(folder / f"{t}-{r}.jpg")
                    if (
                        data["images." + r].tobytes() != start.tobytes()
                        or data["images.goal_" + r].tobytes() != goals[r].tobytes()
                    ):
                        raise ValueError(f"Camera bytes differ: {path}/{r}")
                    obs.update(start.tobytes())
                if (
                    data["state"].tobytes() != state[t].tobytes()
                    or data["action"].tobytes() != action[t : t + 16].tobytes()
                ):
                    raise ValueError(f"State/action bytes differ: {path}")
                obs.update(state[t].tobytes())
                if inputs.setdefault(obs.digest(), row["split"]) != row["split"]:
                    raise ValueError("Observation leaks across splits")
            counts[row["split"]] += 1
    return {
        "windows": dict(counts),
        "unique_current_and_state": len(inputs),
        "unique_admitted_parents": len(parent_splits),
        "cross_split_inputs": 0,
        "cross_split_parents": 0,
        "byte_checks": [
            "six_wire_views_after_preprocessing",
            "measured_state_float32",
            "applied_command_chunk_float32",
            "commanded_target_differences_float64",
            "absolute_gripper_float64",
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("release", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.release), indent=2))
