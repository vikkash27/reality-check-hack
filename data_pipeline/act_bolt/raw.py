"""Exact frozen bolt membership and participant-only packet conversion."""

import hashlib
import io
import json
import tarfile

import numpy as np
from PIL import Image

INDEX_SHA = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
ROLES = ("wrist", "left", "right")
VOLUME = "reality-check-flux3-pilot"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select(index_bytes):
    require(digest(index_bytes) == INDEX_SHA, "Wrong frozen index bytes")
    doc = json.loads(index_bytes)
    seeds = set(doc["selected_train_seeds"])
    parents = []
    for shard in doc["shards"]:
        for ep in shard["episodes"]:
            if ep["family"] != "bolt":
                continue
            if ep["split"] == "train" and ep["seed"] not in seeds:
                continue
            require(ep["split"] in ("train", "validation"), "Unexpected split")
            parents.append(
                dict(ep, shard_path=shard["path"], shard_sha256=shard["sha256"])
            )
    require(
        sum(e["split"] == "train" for e in parents) == 101 and len(parents) == 105,
        "Wrong frozen population",
    )
    for key in ("seed", "parent", "initial_hash", "trajectory_sha256"):
        require(len({e[key] for e in parents}) == len(parents), "Repeated " + key)
    return sorted(parents, key=lambda ep: (ep["split"], ep["seed"]))


def validate_trajectory(journal, steps):
    state, action, target, req = (
        journal[k] for k in ("state", "action", "target", "requested")
    )
    require(state.shape == req.shape == action.shape == (steps, 7), "Wrong row count")
    require(target.shape == (steps + 1, 6), "Wrong commanded-target trace")
    require(
        all(np.isfinite(a).all() for a in (state, action, target, req)), "Nonfinite"
    )
    require(((action[:, 6] >= 0) & (action[:, 6] <= 1)).all(), "Gripper range")
    np.testing.assert_array_equal(action[:, :6], np.diff(target, axis=0))
    np.testing.assert_array_equal(action[:, 6], req[:, 6])
    return state.astype("float32"), action.astype("float32")


def convert(source, ep, output):
    """Write a deterministic parent tar. Preserve JPEG bytes and per-command clock."""
    with tarfile.open(fileobj=io.BytesIO(source), mode="r:") as src:
        prefix = str(ep["seed"]) + "/"

        def read(name):
            return src.extractfile(prefix + name).read()

        meta = json.loads(read("episode.json"))
        require(
            all(meta[k] == ep[k] for k in ep if not k.startswith("shard_")),
            "Parent mismatch",
        )
        require(
            meta["admitted"]
            and meta["success"]
            and meta["replayed"]
            and meta["decoys_clear"]
            and not meta["protective_stop"],
            "Admission mismatch",
        )
        trajectory = read("trajectory.npz")
        require(digest(trajectory) == ep["trajectory_sha256"], "Wrong journal")
        with np.load(io.BytesIO(trajectory), allow_pickle=False) as journal:
            state, action = validate_trajectory(journal, meta["steps"])
        steps = np.array([c["frame"] for c in meta["calls"]], dtype=np.int32)
        phases = np.array([c["phase"] for c in meta["calls"]], dtype=str)
        gaps = np.diff(np.r_[steps, len(action)])
        require(
            steps[0] == 0 and np.all((gaps > 0) & (gaps <= 16)), "Invalid call grid"
        )
        jpgs = [f"{t}-{r}.jpg" for t in ["goal", *steps] for r in ROLES]
        require(
            sorted(prefix + n for n in jpgs)
            == sorted(n for n in src.getnames() if n.endswith(".jpg")),
            "Unaligned JPEG set",
        )
        fields = (
            "seed",
            "parent",
            "split",
            "steps",
            "instruction",
            "initial_hash",
            "trajectory_sha256",
        )
        header = {k: meta[k] for k in fields}
        arrays = io.BytesIO()
        np.savez_compressed(
            arrays, state=state, action=action, call_step=steps, phase=phases
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(".tmp")
        with tarfile.open(tmp, mode="w") as out:

            def put(name, payload):
                item = tarfile.TarInfo(name)
                item.size = len(payload)
                out.addfile(item, io.BytesIO(payload))

            put("episode.json", json.dumps(header, sort_keys=True).encode())
            put("trajectory.npz", arrays.getvalue())
            for name in jpgs:
                data = read(name)
                with Image.open(io.BytesIO(data)) as im:
                    require(
                        (im.format, im.size, im.mode) == ("JPEG", (640, 360), "RGB"),
                        "Wrong camera",
                    )
                    im.load()
                put(name, data)
        tmp.replace(output)
    return dict(
        header,
        raw_sha256=file_sha(output),
        calls=len(steps),
        windows8=int((steps + 8 <= len(action)).sum()),
        jpeg_count=len(jpgs),
    )


def starts(call_step, length, horizon):
    require(horizon > 0, "Invalid action horizon")
    return call_step[call_step + horizon <= length]
