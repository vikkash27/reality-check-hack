"""Write and audit lossless-JPEG LeRobot v3 tables at the 20 Hz action cadence."""

import io
import json
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .prepare import stage_root
from .raw import INDEX_SHA, ROLES, digest, file_sha, require, select


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def features():
    from lerobot.utils.constants import DEFAULT_FEATURES

    joints = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    spec = dict(DEFAULT_FEATURES)
    spec["observation.state"] = {
        "dtype": "float32",
        "shape": (7,),
        "names": joints + ["measured_gripper"],
    }
    spec["action"] = {
        "dtype": "float32",
        "shape": (7,),
        "names": joints + ["absolute_gripper"],
    }
    spec["camera_fresh"] = {"dtype": "bool", "shape": (1,), "names": None}
    spec["camera_step"] = {"dtype": "int64", "shape": (1,), "names": None}
    for prefix in ("", "goal_"):
        for role in ROLES:
            spec["observation.images." + prefix + role] = {
                "dtype": "image",
                "shape": (360, 640, 3),
                "names": ["height", "width", "channels"],
            }
    return spec


class Moments:
    """Accumulate population moments in float64 for train-only normalization."""

    def __init__(self):
        self.data = {}

    def add(self, key, values):
        arr = np.asarray(values, dtype=np.float64)
        batch = [len(arr), arr.min(0), arr.max(0), arr.sum(0), np.square(arr).sum(0)]
        if key not in self.data:
            self.data[key] = batch
            return
        count, lo, hi, sums, squares = self.data[key]
        n, low, high, total, sq = batch
        self.data[key] = [
            count + n,
            np.minimum(lo, low),
            np.maximum(hi, high),
            sums + total,
            squares + sq,
        ]

    def export(self):
        result = {}
        for key, (n, lo, hi, total, squares) in self.data.items():
            mean = total / n
            std = np.sqrt(np.maximum(squares / n - mean**2, 0))
            values = {"min": lo, "max": hi, "mean": mean, "std": std}
            if ".images." in key:
                values = {k: v[:, None, None] for k, v in values.items()}
            result[key] = dict(count=[n], **{k: v.tolist() for k, v in values.items()})
        return result


def encode_parent(
    archive, output, ep, idx, offset, task, schema, moments, image_hashes
):
    n = ep["steps"]
    ticks = np.arange(n, dtype=np.int64)
    with tarfile.open(archive) as tar:
        with np.load(io.BytesIO(tar.extractfile("trajectory.npz").read())) as z:
            state, actions, calls = z["state"], z["action"], z["call_step"]
        held = calls[np.searchsorted(calls, ticks, side="right") - 1]
        fresh = held == ticks
        rows = {
            "index": offset + ticks,
            "frame_index": ticks,
            "episode_index": np.full(n, idx),
            "task_index": np.full(n, task),
            "timestamp": (ticks / 20).astype("float32"),
            "camera_fresh": fresh,
            "camera_step": held,
        }
        rows["observation.state"] = state.tolist()
        rows["action"] = actions.tolist()
        if moments is not None:
            moments.add("observation.state", state[calls])
            moments.add("action", actions)
        for is_goal in (False, True):
            for role in ROLES:
                key = "observation.images." + ("goal_" if is_goal else "") + role
                packets = {}
                for t in ["goal"] if is_goal else calls:
                    jpg = tar.extractfile(f"{t}-{role}.jpg").read()
                    with Image.open(io.BytesIO(jpg)) as im:
                        require(
                            set(im.info)
                            <= {"jfif", "jfif_version", "jfif_unit", "jfif_density"},
                            "Non-JFIF JPEG metadata",
                        )
                        if moments is not None:
                            rgb = np.asarray(im)[::16, ::16].reshape(-1, 3) / 255.0
                            moments.add(key, rgb)
                    image_hashes["goal" if is_goal else "current"].add(digest(jpg))
                    packets[t] = {"bytes": jpg, "path": None}
                rows[key] = (
                    [packets["goal"]] * n if is_goal else [packets[t] for t in held]
                )
    table = pa.Table.from_pydict(rows, schema=schema)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output, compression="zstd", dictionary_pagesize_limit=1 << 24)
    # Compare every persisted field, including JPEG bytes, held timestamps, all state/action cells.
    require(
        pq.read_table(output).equals(table), f"Parquet readback failed: {ep['parent']}"
    )
    return dict(
        episode_index=idx,
        length=n,
        tasks=[ep["instruction"]],
        dataset_from_index=offset,
        dataset_to_index=offset + n,
        call_step=calls.tolist(),
        **{
            "data/chunk_index": 0,
            "data/file_index": idx,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        },
    )


def build_split(root, stage, split, parents, spec, schema, moments, hashes):
    episodes = []
    instructions = sorted({p["instruction"] for p in parents})
    meta = root / "meta"
    episode_file = meta / "episodes/chunk-000/file-000.parquet"
    episode_file.parent.mkdir(parents=True)
    pd.DataFrame(
        {"task_index": range(len(instructions))},
        index=pd.Index(instructions, name="task"),
    ).to_parquet(meta / "tasks.parquet")
    offset = 0
    for i, ep in enumerate(parents):
        archive = stage / ep["raw"]
        require(file_sha(archive) == ep["raw_sha256"], "Raw archive changed")
        output = root / f"data/chunk-000/file-{i:03d}.parquet"
        meta_row = encode_parent(
            archive,
            output,
            ep,
            i,
            offset,
            instructions.index(ep["instruction"]),
            schema,
            moments,
            hashes,
        )
        episodes.append(meta_row)
        offset += ep["steps"]
        if i % 10 == 0:
            print(f"{split}: {i + 1}/{len(parents)}", flush=True)
    pq.write_table(pa.Table.from_pylist(episodes), episode_file)
    write_json(
        meta / "info.json",
        {
            "codebase_version": "v3.0",
            "robot_type": "ur12e_robotiq_2f140",
            "fps": 20,
            "total_frames": offset,
            "total_episodes": len(parents),
            "total_tasks": len(instructions),
            "features": spec,
            "splits": {split: f"0:{len(parents)}"},
            "video_path": None,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        },
    )


def publish(volume):
    from lerobot.datasets.feature_utils import get_hf_features_from_features

    stage = stage_root(volume)
    parents = json.loads((stage / "parents.json").read_bytes())
    frozen = select(
        (volume / f"datasets/scale-public/v1/indexes/{INDEX_SHA}.json").read_bytes()
    )
    require(
        len(frozen) == len(parents)
        and all(
            all(p[k] == v for k, v in f.items())
            for f, p in zip(frozen, parents, strict=True)
        ),
        "Raw membership mismatch",
    )
    spec = features()
    schema = get_hf_features_from_features(spec).arrow_schema
    moments = Moments()
    hashes = {s: defaultdict(set) for s in ("train", "validation")}
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        for split, split_hashes in hashes.items():
            subset = [p for p in parents if p["split"] == split]
            folder = root / "lerobot" / split
            build_split(
                folder,
                stage,
                split,
                subset,
                spec,
                schema,
                moments if split == "train" else None,
                split_hashes,
            )
            write_json(folder / "meta/stats.json", moments.export())
        overlap = {
            k: len(hashes["train"][k] & hashes["validation"][k])
            for k in ("current", "goal")
        }
        files = {
            p.relative_to(root).as_posix(): file_sha(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        files.update({p["raw"]: p["raw_sha256"] for p in parents})
        manifest = {
            "source_index_sha256": INDEX_SHA,
            "volume": "reality-check-flux3-pilot",
            "fps": 20,
            "camera_order": ROLES,
            "splits": {
                s: [p["seed"] for p in parents if p["split"] == s] for s in hashes
            },
            "parents": parents,
            "cross_split_identical_jpeg_counts": overlap,
            "files": files,
            "action": "applied six joint-target increments in radians + absolute gripper",
            "stats": "train only: state at calls, action at all steps, RGB spatial stride 16 at calls and once per parent per goal",
            "stamp_policy": "JPEGs contain plain JFIF headers only. camera_step and camera_fresh are bookkeeping; phase and seed are outside policy input.",
        }
        manifest_path = root / "manifest.json"
        write_json(manifest_path, manifest)
        dest = volume / "datasets/act-bolt-v1" / file_sha(manifest_path)
        for name, expected in files.items():
            src = (stage if name.startswith("raw/") else root) / name
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                tmp = target.with_suffix(".partial")
                shutil.copyfile(src, tmp)
                require(file_sha(tmp) == expected, "Volume readback mismatch")
                tmp.replace(target)
            else:
                require(file_sha(target) == expected, "Conflicting published bytes")
        # The manifest is the completion marker. Its hash is the release directory.
        tmp = dest / "manifest.partial"
        shutil.copyfile(manifest_path, tmp)
        tmp.replace(dest / "manifest.json")
        print("PUBLISHED", dest, flush=True)


if __name__ == "__main__":
    publish(Path(sys.argv[1]))
