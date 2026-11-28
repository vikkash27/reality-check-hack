"""Verify canonical source bytes and cache fresh observation windows on a CPU worker."""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from .spec import CAMERAS, HORIZON, INDEX, SIZE


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rgb(jpeg):
    with Image.open(io.BytesIO(jpeg)) as im:
        return np.asarray(
            im.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)
        ).transpose(2, 0, 1)


def episode(tar, ep):
    def read(name):
        return tar.extractfile(f"{ep['seed']}/{name}").read()

    m = json.loads(read("episode.json"))
    if (
        any(m[k] != v for k, v in ep.items())
        or not all(m[k] for k in ("replayed", "admitted", "success", "decoys_clear"))
        or m["protective_stop"]
    ):
        raise ValueError("Admission mismatch")
    buf = read("trajectory.npz")
    if hashlib.sha256(buf).hexdigest() != ep["trajectory_sha256"]:
        raise ValueError("Trajectory mismatch")
    with np.load(io.BytesIO(buf), allow_pickle=False) as z:
        state, action = z["state"], z["action"]
        np.testing.assert_array_equal(action[:, :6], np.diff(z["target"], axis=0))
        np.testing.assert_array_equal(action[:, 6], z["requested"][:, 6])
    if (
        state.shape != action.shape
        or state.shape != (m["steps"], 7)
        or not np.isfinite([state, action]).all()
    ):
        raise ValueError("Invalid trajectory")
    frames = [c["frame"] for c in m["calls"]]
    if frames != sorted(set(frames)) or frames[0] != 0:
        raise ValueError("Invalid decision frames")
    for t in frames:
        if t + HORIZON <= len(state):
            yield (
                np.stack([rgb(read(f"{t}-{r}.jpg")) for r in CAMERAS]),
                state[t],
                action[t : t + HORIZON],
                ep["seed"],
                t,
            )


def prepare(volume, out):
    import zstandard

    source = volume / f"datasets/scale-public/v1/indexes/{INDEX}.json"
    if digest(source) != INDEX:
        raise ValueError("Source index digest mismatch")
    index = json.loads(source.read_bytes())
    frozen = json.loads(Path(__file__).with_name("parents.json").read_bytes())
    found = {k: [] for k in frozen}
    for shard in index["shards"]:
        members = {
            f"{e['seed']}.tar": e for e in shard["episodes"] if e["family"] == "bolt"
        }
        if not members:
            continue
        p = volume / shard["path"]
        if digest(p) != shard["sha256"]:
            raise ValueError("Shard digest mismatch")
        with (
            p.open("rb") as f,
            zstandard.ZstdDecompressor(max_window_size=2**27).stream_reader(f) as dec,
            tarfile.open(fileobj=dec, mode="r|") as stream,
        ):
            for member in stream:
                ep = members.pop(member.name, None)
                if ep is None:
                    continue
                split = ep["split"]
                if ep["parent"] not in frozen[split] or (
                    split == "train" and ep["seed"] not in index["selected_train_seeds"]
                ):
                    raise ValueError("Unregistered parent")
                with tarfile.open(
                    fileobj=io.BytesIO(stream.extractfile(member).read())
                ) as tar:
                    rows = list(episode(tar, ep))
                if not rows:
                    raise ValueError("Empty episode")
                images, state, action, seeds, frames = map(np.stack, zip(*rows))
                dest = out / split
                dest.mkdir(exist_ok=True, parents=True)
                np.savez(
                    dest / f"{ep['seed']}.npz",
                    images=images,
                    state=state.astype("f4"),
                    action=action.astype("f4"),
                    seeds=seeds,
                    frames=frames,
                )
                found[split].append(ep["parent"])
        if members:
            raise ValueError("Missing episodes")
    if {k: sorted(v) for k, v in found.items()} != frozen:
        raise ValueError("Parent set mismatch")
    (out / "READY.json").write_text(json.dumps(found))
    print("PREPARED", {k: len(v) for k, v in found.items()}, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
