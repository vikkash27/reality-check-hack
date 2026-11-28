"""Stream the pinned archives on a mounted private Volume, auditing before publication."""

import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import zstandard

from . import raw


def stage_root(volume):
    return (
        volume
        / "datasets/act-bolt-work"
        / raw.digest((raw.INDEX_SHA + raw.file_sha(Path(raw.__file__))).encode())
    )


def prepare(volume):
    index = volume / f"datasets/scale-public/v1/indexes/{raw.INDEX_SHA}.json"
    parents = raw.select(index.read_bytes())
    dest = stage_root(volume)
    by_shard = defaultdict(dict)
    for ep in parents:
        by_shard[ep["shard_path"]][str(ep["seed"]) + ".tar"] = ep
    records = []
    for remote, subset in by_shard.items():
        path = volume / remote
        raw.require(
            raw.file_sha(path) == next(iter(subset.values()))["shard_sha256"],
            "Wrong shard",
        )
        with (
            path.open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f) as dec,
            tarfile.open(fileobj=dec, mode="r|") as stream,
        ):
            for member in stream:
                ep = subset.pop(member.name, None)
                if ep is None:
                    continue
                relative = f"raw/{ep['split']}/{ep['seed']}.tar"
                result = raw.convert(
                    stream.extractfile(member).read(), ep, dest / relative
                )
                records.append(
                    dict(
                        ep,
                        **{k: v for k, v in result.items() if k not in ep},
                        raw=relative,
                    )
                )
        raw.require(not subset, "Missing registered parent")
        print(f"Converted {len(records)}/{len(parents)}", flush=True)
    records.sort(key=lambda e: (e["split"], e["seed"]))
    (dest / "parents.json").write_text(json.dumps(records, indent=2) + "\n")
    print("RAW_READY", dest, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
