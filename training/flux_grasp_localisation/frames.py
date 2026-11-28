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
        ):
            with tarfile.open(fileobj=stream, mode="r|") as shard:
                for member in shard:
                    ep = wanted.pop(member.name, None)
                    if ep is None:
                        continue
                    dest = root / str(ep["seed"])
                    dest.mkdir()
                    with tarfile.open(
                        fileobj=io.BytesIO(shard.extractfile(member).read())
                    ) as src:

                        def get(filename):
                            return src.extractfile(f"{ep['seed']}/{filename}").read()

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
    import numpy as np
    import time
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
    with (output / "native.npz").open("xb") as f:
        np.savez_compressed(f, **maps)
    return {
        "rows": len(maps),
        "gpu": encoder.torch.cuda.get_device_name(),
        "peak_bytes": encoder.torch.cuda.max_memory_allocated(),
        "three_view_ms_p50_p95": (1000 * np.percentile(timings, [50, 95])).tolist(),
    }


if __name__ == "__main__":
    import sys

    stage, directory = sys.argv[1:]
    root = Path(directory)
    result = {"collect": collect, "encode": encode}[stage](Path("/volume"), root)
    print(json.dumps(result), flush=True)
