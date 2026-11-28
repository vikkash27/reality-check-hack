"""Audit paired wire captures and export successful teacher windows for FLUX."""

import argparse
import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from training.playground_fit_data import HORIZON, frame_array, sha256
from training.transfer_fit_data import STREAMS, read, validate

from .common import PROTOCOL, cases, digest, encoded


def load_row(root, split, arm, seed, condition):
    folder = root / split / arm
    row = json.loads((folder / f"{seed}-{condition}.json").read_bytes())
    if [row[k] for k in ("seed", "condition", "split", "arm")] != [
        seed,
        condition,
        split,
        arm,
    ]:
        raise ValueError("Episode identity mismatch")
    return folder, row


def pair_packets(folder, record):
    key = record["pair_sha256"]
    wire = gzip.decompress((folder / (key + ".json.gz")).read_bytes())
    if digest(wire) != key:
        raise ValueError("Pair checksum mismatch")
    pair = json.loads(wire)
    pre, post = pair["pre"], pair["post"]
    if (
        pre["step"] != record["pre_step"]
        or post["step"] != record["post_step"]
        or pre["step"] >= post["step"]
        or pre["goal"] != post["goal"]
        or pre["instruction"] != post["instruction"]
        or pre["episode_id"] != post["episode_id"]
    ):
        raise ValueError("Pair does not describe one ordered grasp")
    return pre, post


def load_commands(folder, row):
    stem = f"{row['seed']}-{row['condition']}"
    wire = gzip.decompress((folder / (stem + ".commands.gz")).read_bytes())
    if digest(wire) != row["issued_applied_sha256"]:
        raise ValueError("Command journal checksum mismatch")
    commands = json.loads(wire)
    if [r[0] for r in commands] != list(range(row["steps"])):
        raise ValueError("Command journal is not contiguous")
    applied = np.asarray([r[2] for r in commands], dtype="<f8")
    if digest(applied.tobytes()) != row["applied_sha256"]:
        raise ValueError("Applied command digest mismatch")
    for pair in row["pairs"]:
        if digest(applied[: pair["post_step"]].tobytes()) != pair["prefix_sha256"]:
            raise ValueError("Commands do not precede verification packet")
    return applied, np.array([r[3] for r in commands], dtype=bool)


def training_arrays(post, actions):
    array = {}
    for key in STREAMS:
        role = key.split(".")[1].removeprefix("goal_")
        goal = key.startswith("images.goal_")
        raw = post["goal" if goal else "images"][role]
        with Image.open(io.BytesIO(base64.b64decode(raw))) as im:
            array[key] = frame_array(im)[None]
    p = post["proprio"]
    array["state"] = np.asarray([*p["joint_pos"], p["gripper"]], dtype=np.float32)
    array["action"] = actions.astype(np.float32)
    validate(array)
    return array


def export(root, out):
    out.mkdir(parents=True, exist_ok=False)
    windows, manifest = [], []
    for split in ("train", "validation"):
        for seed, room, cond in cases(split):
            folder, row = load_row(root, split, "handcrafted", seed, cond)
            applied, injected = load_commands(folder, row)
            manifest.append(
                {
                    k: row[k]
                    for k in (
                        "seed",
                        "split",
                        "room",
                        "condition",
                        "target",
                        "reset_state",
                        "reset_packet",
                        "attempts",
                        "retries",
                        "success",
                        "end",
                        "pairs",
                        "issued_applied_sha256",
                    )
                }
            )
            for pair in row["pairs"]:
                _, post = pair_packets(folder, pair)
                t = post["step"]
                stage = pair["decision"]
                correct = (stage == "retry" and not pair["acquired"]) or (
                    stage == "transfer" and pair["acquired"]
                )
                if (
                    not row["success"]
                    or row["wrong_touched"]
                    or row["wrong_moved"]
                    or row["violations"]
                    or not correct
                    or t + HORIZON > len(applied)
                    or injected[t : t + HORIZON].any()
                ):
                    continue
                path = out / f"{seed}-{cond}-{t}.npz"
                np.savez_compressed(
                    path, **training_arrays(post, applied[t : t + HORIZON])
                )
                windows.append(
                    {
                        "file": path.name,
                        "sha256": sha256(path),
                        "instruction": post["instruction"],
                        "parent": str(seed),
                        "scene_group": str(seed),
                        "split": split,
                        "task": PROTOCOL["task"],
                        "object_id": row["target"],
                        "family": PROTOCOL["task"],
                        "seed": seed,
                        "frame": t,
                        "variant": cond,
                        "panel": "grasp_outcome",
                        "acquired": pair["acquired"],
                        "decision": stage,
                        "pre_step": pair["pre_step"],
                        "pair_sha256": pair["pair_sha256"],
                        "commands_sha256": row["issued_applied_sha256"],
                    }
                )
    (out / "pairs.json").write_bytes(encoded(manifest))
    (out / "manifest.json").write_bytes(
        encoded(
            {
                "windows": windows,
                "source": {
                    "executor": PROTOCOL["handcrafted"],
                    "pairs_sha256": sha256(out / "pairs.json"),
                    "units": "applied commanded-target increment radians plus absolute gripper",
                },
            }
        )
    )
    loaded, arrays, _ = read([out])
    if len(loaded) != len(windows) or len(arrays) != len(windows):
        raise ValueError("FLUX loader missed a window")
    print(
        f"Validated {len(windows)} six-view FLUX windows across {len(manifest)} episodes"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.root, args.output)
