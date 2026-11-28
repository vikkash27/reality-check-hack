"""Extract two decision frames per frozen parent from the original signed journals."""

import hashlib
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

DATA = "328b1e53fc911c77afd38cdc4b3d067e8ea899b7f8ef49f7e287db4f2b49d4f3"
BASE = "d540a6a8034004c43eb81758d2ca6ab645882126"
ROLES = ("wrist", "left", "right")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def decision_pair(calls):
    # Stop before the first close. A later retry cannot label an earlier approach.
    prefix = []
    for call in calls:
        if call["phase"] in {"close", "head_close"}:
            break
        prefix.append(call)
    else:
        raise ValueError("Missing first close")
    early = [c["frame"] for c in prefix if c["phase"] in {"approach", "head_approach"}]
    late = [c["frame"] for c in prefix if c["phase"] in {"descend", "head_descend"}]
    pair = (early[len(early) // 2], late[-1])
    if pair[0] >= pair[1]:
        raise ValueError("Unordered approach decisions")
    return pair


def collect(volume, output):
    import zstandard

    manifest = volume / "datasets/act-bolt-v1" / DATA / "manifest.json"
    if digest(manifest) != DATA:
        raise ValueError("Changed parent manifest")
    groups = defaultdict(dict)
    parents = json.loads(manifest.read_bytes())["parents"]
    if len(parents) != 105 or sum(ep["split"] == "train" for ep in parents) != 101:
        raise ValueError("Unexpected population")
    for ep in parents:
        groups[ep["shard_path"]][str(ep["seed"]) + ".tar"] = ep
    root = output / "samples"
    root.mkdir(parents=True, exist_ok=False)
    for name, wanted in groups.items():
        path = volume / name
        if digest(path) != next(iter(wanted.values()))["shard_sha256"]:
            raise ValueError("Shard hash mismatch")
        with (
            path.open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f) as stream,
            tarfile.open(fileobj=stream, mode="r|") as shard,
        ):
            for member in shard:
                ep = wanted.pop(member.name, None)
                if ep is None:
                    continue
                dest = root / str(ep["seed"])
                dest.mkdir()
                with tarfile.open(
                    fileobj=io.BytesIO(shard.extractfile(member).read())
                ) as src:

                    def get(filename, prefix=ep["seed"]):
                        return src.extractfile(f"{prefix}/{filename}").read()

                    metadata = get("episode.json")
                    meta = json.loads(metadata)
                    if any(
                        meta[k] != ep[k]
                        for k in (
                            "parent",
                            "split",
                            "initial_hash",
                            "trajectory_sha256",
                        )
                    ):
                        raise ValueError("Parent mismatch")
                    (dest / "episode.json").write_bytes(metadata)
                    (dest / "trajectory.npz").write_bytes(get("trajectory.npz"))
                    if digest(dest / "trajectory.npz") != ep["trajectory_sha256"]:
                        raise ValueError("Journal mismatch")
                    for t in decision_pair(meta["calls"]):
                        for role in ROLES:
                            name = f"{t}-{role}.jpg"
                            (dest / name).write_bytes(get(name))
        if wanted:
            raise ValueError("Missing parent")
    with tarfile.open(output / "samples.tar", "x") as tar:
        tar.add(root, arcname="samples")


def encode(volume, output):
    import time

    import numpy as np

    from training.nut_perception.native import Encoder

    encoder = Encoder(volume / "models" / BASE)
    maps, timings = {}, []
    for parent in sorted((output / "samples").iterdir()):
        for t in decision_pair(
            json.loads((parent / "episode.json").read_bytes())["calls"]
        ):
            jpeg = [(parent / f"{t}-{r}.jpg").read_bytes() for r in ROLES]
            start = time.monotonic()
            maps[f"{parent.name}_{t}"] = encoder.batch(jpeg)
            timings.append(time.monotonic() - start)
            if len(maps) % 50 == 0:
                print(f"{len(maps)} aligned decisions encoded", flush=True)
    with (output / "native.npz").open("xb") as f:
        np.savez_compressed(f, **maps)
    return {
        "rows": len(maps),
        "gpu": encoder.torch.cuda.get_device_name(),
        "peak_bytes": encoder.torch.cuda.max_memory_allocated(),
        "three_view_ms_p50_p95": (1000 * np.percentile(timings, [50, 95])).tolist(),
    }


def reuse_coarse(volume, output):
    """Slice only the two frames of interest after the hybrid cache is published."""
    import numpy as np

    cache = volume / "runs/act-flux-bolt/encoder-swap01/cache"
    marker_path = cache / "complete.json"
    if (
        digest(marker_path)
        != "dc605d6d969cfc0ccec61ba7ef60a40007daffd3de4df4ac0e7a488d00fbe389"
    ):
        raise ValueError("Unexpected published cache digest")
    marker = json.loads(marker_path.read_bytes())
    if (
        marker["base"] != BASE
        or marker["source"] != DATA
        or marker["rows"] != {"train": 3942, "validation": 161}
    ):
        raise ValueError("Incomplete or unrelated shared cache")
    maps = {}
    for parent in sorted((output / "samples").iterdir()):
        meta = json.loads((parent / "episode.json").read_bytes())
        name = f"{meta['split']}/{parent.name}.npz"
        if digest(cache / name) != marker["files"][name]:
            raise ValueError("Changed cache record")
        with np.load(cache / name, allow_pickle=False) as sample:
            if not np.all(sample["seeds"] == meta["seed"]):
                raise ValueError("Mismatched parent")
            for t in decision_pair(meta["calls"]):
                ids = np.flatnonzero(sample["frames"] == t)
                if len(ids) != 1:
                    raise ValueError("Mismatched frame")
                maps[f"{parent.name}_{t}"] = sample["images"][ids[0]].transpose(
                    0, 2, 3, 1
                )
    with (output / "coarse.npz").open("xb") as f:
        np.savez_compressed(f, **maps)
    return {"paired_rows": len(maps), "shared_cache": digest(cache / "complete.json")}


if __name__ == "__main__":
    import sys

    stage, directory = sys.argv[1:]
    root = Path(directory)
    result = {"collect": collect, "encode": encode, "coarse": reuse_coarse}[stage](
        Path("/volume"), root
    )
    print(json.dumps(result), flush=True)
