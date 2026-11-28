"""Decode the signed original cloud corpus into one spatial-policy file per physical layout."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image
import zstandard

INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
VIEWS = ("wrist", "left", "right")
SIZE = (96, 54)
HORIZON = 6


def pixels(blob):
    with Image.open(io.BytesIO(blob)) as im:
        if im.size != (640, 360):
            raise ValueError(f"Unexpected native sensor size {im.size}")
        return np.asarray(im.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR))


def one_parent(source, row, out):
    with tarfile.open(fileobj=io.BytesIO(source.read()), mode="r:") as episode:
        def read(name):
            return episode.extractfile(f"{row['seed']}/{name}").read()
        meta = json.loads(read("episode.json"))
        if any(meta[k] != v for k, v in row.items()):
            raise ValueError("Episode identity changed")
        if not all(meta[k] for k in ("admitted", "replayed", "success", "decoys_clear")) or meta["protective_stop"]:
            raise ValueError("Failed or stopped episode")
        trajectory = read("trajectory.npz")
        if sha256(trajectory).hexdigest() != row["trajectory_sha256"]:
            raise ValueError("Action journal hash changed")
        with np.load(io.BytesIO(trajectory), allow_pickle=False) as z:
            state, actions, targets = z["state"], z["action"], z["target"]
        if not np.array_equal(np.diff(targets,axis=0), actions[:,:6]):
            raise ValueError("Joint labels differ from commanded target increments")
        if not (np.isfinite(state).all() and np.isfinite(actions).all() and np.max(abs(actions[:,:6])) <= .050001
                and 0 <= actions[:,6].min() <= actions[:,6].max() <= 1):
            raise ValueError("Invalid measured state or applied labels")
        calls = meta["calls"]
        frame = np.array([c["frame"] for c in calls], dtype=np.int32)
        if len(set(frame)) != len(frame) or frame.min() != 0 or np.any(np.diff(frame) <= 0):
            raise ValueError("Missing initial call or repeated call frame")
        ids = frame[:,None] + np.arange(HORIZON)
        mask = ids < len(actions)
        clipped = np.minimum(ids,len(actions)-1)
        current = np.stack([[pixels(read(f"{t}-{v}.jpg")) for v in VIEWS] for t in frame])
        goal = np.stack([pixels(read(f"goal-{v}.jpg")) for v in VIEWS])
        path = out / (str(row["seed"]) + ".npz")
        # Rows masked at the episode end never enter the loss. Keep all valid terminal-release targets.
        np.savez(path, current=current, goal=goal, state=state[frame].astype("float32"),
                 frame=frame, actions=actions[clipped].astype("float32"), mask=mask,
                 targets_at_obs=targets[frame].astype("float32"),
                 phase=np.array([str(c["phase"]) for c in calls]), instruction=meta["instruction"])
    return dict(**row, file=path.name, sha256=sha256(path.read_bytes()).hexdigest(), scene_group=meta["scene_group"],
                windows=len(frame), valid_action_rows=int(mask.sum()), instruction=meta["instruction"],
                sampling_phases=dict(Counter(str(c["phase"]) for c in calls)))


def main(volume, out):
    encoded = (volume / f"datasets/scale-public/v1/indexes/{INDEX}.json").read_bytes()
    if sha256(encoded).hexdigest() != INDEX:
        raise ValueError("Wrong original index")
    index = json.loads(encoded)
    selected = set(index["selected_train_seeds"])
    result = []
    out.mkdir(parents=True, exist_ok=False)
    for i, shard in enumerate(index["shards"]):
        members = {str(r["seed"]) + ".tar":r for r in shard["episodes"]
                   if r["seed"] in selected or r["split"] == "validation"}
        if not members:
            continue
        blob = (volume / shard["path"]).read_bytes()
        if sha256(blob).hexdigest() != shard["sha256"]:
            raise ValueError("Raw shard hash mismatch")
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as stream:
            with tarfile.open(fileobj=stream,mode="r|") as tar:
                for m in tar:
                    if m.name in members:
                        result.append(one_parent(tar.extractfile(m), members.pop(m.name), out))
        if members:
            raise ValueError("Missing parent")
        if i % 5 == 0:
            print("parents", len(result), flush=True)
    counts = dict(Counter(r["split"] for r in result))
    if counts != {"train":300,"validation":12} or {r["seed"] for r in result if r["split"]=="train"} != selected:
        raise ValueError("Original split membership changed")
    if len({r["initial_hash"] for r in result}) != len(result) or len({r["scene_group"] for r in result})!=len(result):
        raise ValueError("Sibling identity across parent files")
    manifest = dict(index_sha256=INDEX, image_size=SIZE, camera_order=VIEWS, horizon=HORIZON,
                    train_parents=300, validation_parents=12, records=sorted(result,key=lambda r:r["seed"]))
    (out/"manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print(json.dumps(dict(counts=counts, windows=dict((s,sum(r["windows"] for r in result if r["split"]==s)) for s in counts),
                          manifest=sha256((out/"manifest.json").read_bytes()).hexdigest())),flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
