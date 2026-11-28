"""Stream six-view training windows with aligned public state and 16 real applied commands."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

from training.playground_fit_data import frame_array
from training.transfer_fit_data import validate

from .protocol import PACK, STOCK, case

ROLES = ("wrist", "left", "right")
VOLUME = "reality-check-flux3-pilot"


@contextmanager
def get(remote, sha):
    mount = os.environ.get("SCALE_VOLUME_MOUNT")
    if mount:
        root = Path(mount).resolve(strict=True)
        artifact = (root / remote).resolve(strict=True)
        if not artifact.is_relative_to(root):
            raise ValueError("Volume path escaped the mount")
        with artifact.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("Mounted artifact digest mismatch")
        yield artifact
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "archive"
        subprocess.run(
            ["modal", "volume", "get", "-e", "main", VOLUME, remote, str(path)],
            stdout=subprocess.DEVNULL,
            check=True,
        )
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("Private artifact digest mismatch")
        yield path


def index(source):
    path = Path(source)
    if path.is_file():
        doc = json.loads(path.read_text())
    else:
        if len(source) != 64 or any(c not in "0123456789abcdef" for c in source):
            raise ValueError("Supply a SHA-256 index or local index.json")
        with get(f"datasets/scale-public/v1/indexes/{source}.json", source) as path:
            doc = json.loads(path.read_text())
    if (doc["stock"], doc["pack"], doc["volume"]) != (STOCK, PACK, VOLUME):
        raise ValueError("Unexpected collection provenance")
    seeds, resets = set(), set()
    for shard in doc["shards"]:
        for ep in shard["episodes"]:
            if ep["seed"] in seeds or ep["initial_hash"] in resets:
                raise ValueError("Duplicated reset in release")
            seeds.add(ep["seed"])
            resets.add(ep["initial_hash"])
    return doc


def episode_windows(fileobj, ep, per_episode):
    with tarfile.open(fileobj=io.BytesIO(fileobj.read()), mode="r:") as tar:

        def read(name):
            return tar.extractfile(str(ep["seed"]) + "/" + name).read()

        def image(name):
            with Image.open(io.BytesIO(read(name))) as img:
                return frame_array(img)[None]

        m = json.loads(read("episode.json"))
        if (
            any(ep[k] != m[k] for k in ep)
            or not (
                m["admitted"] and m["replayed"] and m["success"] and m["decoys_clear"]
            )
            or m["protective_stop"]
        ):
            raise ValueError("Episode admission mismatch")
        if any(
            m[k] != v for k, v in case(m["family"], m["ordinal"], m["split"]).items()
        ):
            raise ValueError("Undeclared layout")
        raw = read("trajectory.npz")
        if hashlib.sha256(raw).hexdigest() != ep["trajectory_sha256"]:
            raise ValueError("Trajectory digest mismatch")
        with np.load(io.BytesIO(raw), allow_pickle=False) as journal:
            states, actions = journal["state"], journal["action"]
        if len(states) != len(actions) or len(states) != m["steps"]:
            raise ValueError("Incomplete journal")
        goals = {"images.goal_" + r: image(f"goal-{r}.jpg") for r in ROLES}
        starts = [c for c in m["calls"] if c["frame"] + 16 <= m["steps"]]
        if per_episode:
            starts = [
                starts[i]
                for i in np.linspace(0, len(starts) - 1, min(per_episode, len(starts)))
                .round()
                .astype(int)
            ]
        for call in starts:
            t = call["frame"]
            arrays = dict(goals)
            arrays.update({"images." + r: image(f"{t}-{r}.jpg") for r in ROLES})
            arrays.update(
                state=states[t].astype("float32"),
                action=actions[t : t + 16].astype("float32"),
            )
            validate(arrays)
            row = {
                k: m[k]
                for k in (
                    "seed",
                    "parent",
                    "split",
                    "family",
                    "task",
                    "scene_group",
                    "variant",
                    "instruction",
                )
            }
            yield dict(row, frame=t), arrays


def windows(source, split="train", per_episode=None):
    doc = index(source)
    selected = doc.get("selected_train_seeds")
    selected = set(selected) if selected is not None and split == "train" else None
    for shard in doc["shards"]:
        yield from shard_windows(shard, split, per_episode, selected)


def shard_windows(shard, split, per_episode, selected=None):
    members = {str(e["seed"]) + ".tar": e for e in shard["episodes"]}
    if split is not None and not any(e["split"] == split for e in members.values()):
        return
    with (
        get(shard["path"], shard["sha256"]) as path,
        subprocess.Popen(
            ["zstd", "-dc", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as z,
    ):
        try:
            with tarfile.open(fileobj=z.stdout, mode="r|") as tar:
                for member in tar:
                    ep = members.pop(member.name)
                    if (split is None or ep["split"] == split) and (
                        selected is None or ep["seed"] in selected
                    ):
                        yield from episode_windows(
                            tar.extractfile(member), ep, per_episode
                        )
            # Drain any remaining tar padding before checking the decoder.
            z.stdout.read()
            if z.wait() or members:
                raise ValueError("Incomplete shard")
        finally:
            z.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--per-episode", type=int)
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    import itertools

    count = 0
    seeds = set()
    for row, arrays in itertools.islice(
        windows(a.source, a.split, a.per_episode), a.limit
    ):
        seeds.add(row["seed"])
        count += 1
    print(json.dumps({"episodes": len(seeds), "windows": count, "split": a.split}))
