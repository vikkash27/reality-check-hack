"""Fit only predeclared training parents, checking archives for externally collected parents."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .head import ReleaseOffsetRidge, cache, digest, state, visual

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_text())


def verify_archive(meta, folder):
    episode = json.loads((folder / "episode.json").read_text())
    if episode["split"] != "train" or episode["seed"] != meta["seed"]:
        raise ValueError("archive is not the declared training parent")
    tr = folder / "trajectory.npz"
    if digest(tr) != episode["trajectory_sha256"]:
        raise ValueError("archive trajectory digest mismatch")
    with np.load(tr, allow_pickle=False) as z:
        hashes = hashlib.sha256("".join(z["hashes"].astype(str)).encode()).hexdigest()
        actions = hashlib.sha256(z["action"].astype("<f8").tobytes()).hexdigest()
    if (meta["state_sequence"], meta["executed_actions"]) != (hashes, actions):
        raise ValueError(f"teacher replay mismatch for {meta['seed']}")
    if meta["observation"]:
        t = meta["observation"]["step"]
        image = (
            folder / "images" / f"{t:04}-wrist.jpg"
            if (folder / "images").exists()
            else folder / f"{t}-wrist.jpg"
        )
        if digest(image) != meta["observation"]["sha256"]:
            raise ValueError("teacher wrist JPEG mismatch")
    return dict(
        episode_sha256=digest(folder / "episode.json"), trajectory_sha256=digest(tr)
    )


def admission(root, pilot, curriculum):
    parents = []
    for group in ("pilot_train", "fresh_train", "curriculum_train"):
        for seed in PLAN[group]:
            directory = root / "scripted" / str(seed)
            meta = json.loads((directory / "result.json").read_text())
            if (meta["group"], meta["seed"], meta["mode"]) != (group, seed, "scripted"):
                raise ValueError("wrong baseline row")
            parent = dict(
                seed=seed,
                group=group,
                baseline_sha256=digest(directory / "result.json"),
            )
            if group == "pilot_train":
                parent.update(
                    verify_archive(
                        meta, pilot / "episodes" / f"bolt_to_tray:{seed}" / "clean"
                    )
                )
            if group == "curriculum_train":
                parent.update(
                    verify_archive(meta, curriculum / "episodes" / f"{seed}-clean")
                )
            parents.append(parent)
            if not meta["observation"] or meta["protective_stop"]:
                continue
            image = directory / "wrist.jpg"
            sample = meta["observation"] | {"jpeg": image.read_bytes()}
            if digest(image) != sample["sha256"]:
                raise ValueError("different observation")
            parent.update(
                input_sha256=sample["sha256"],
                target_local_m=meta["target_local_m"],
                gripper=sample["gripper"],
                heading=sample["heading"],
            )
    record = dict(
        cls="ReleaseOffsetRidge",
        heads={},
        parents=parents,
        calibration_sha256=digest(pilot / "weights" / "calibration.npz"),
        protocol_sha256=digest(Path(__file__).with_name("protocol.json")),
        source=PLAN["baseline"],
        native_revision="d540a6a8034004c43eb81758d2ca6ab645882126",
    )
    return record


def fit(root, record):
    inputs, labels = [], []
    for parent in record["parents"]:
        key = parent.get("input_sha256")
        if key is None:
            continue
        parent["embedding_sha256"] = digest(root / "maps" / (key + ".npy"))
        inputs.append(
            dict(
                sha256=key,
                jpeg=(root / "rgb" / (key + ".jpg")).read_bytes(),
                gripper=parent["gripper"],
                heading=parent["heading"],
            )
        )
        labels.append(parent["target_local_m"])
    for kind in ("flux", "rgb", "rgb_only"):
        features = np.stack([visual(kind, s, cache(root)) for s in inputs])
        states = np.stack([state(s) for s in inputs])
        if kind == "rgb_only":
            states = np.zeros_like(states)
        model = ReleaseOffsetRidge.fit(kind, features, states, np.stack(labels))
        path = root / (kind + ".npz")
        model.save(path)
        record["heads"][kind] = digest(path)
    (root / "frozen.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot", "curriculum"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    fit(args.root, admission(args.root, args.pilot, args.curriculum))
