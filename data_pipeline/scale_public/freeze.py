"""Seal the existing 300 members in physically exact archives and preserve surplus receipts."""

import argparse
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

import modal

from .publish import PREFIX, VOLUME, digest, dump, upload


def freeze(root):
    vol = modal.Volume.from_name(VOLUME, environment_name="main")
    stop = root / "stopped"
    stop.mkdir(exist_ok=True)
    milestone = root / "milestones/index-300.json"
    doc = json.loads(milestone.read_text())
    allowed = set(doc["selected_train_seeds"])
    if len(allowed) != 300:
        raise ValueError("Incorrect release size")
    physical = []
    for shard in doc["shards"]:
        keep = [
            e
            for e in shard["episodes"]
            if e["split"] == "validation" or e["seed"] in allowed
        ]
        if len(keep) == len(shard["episodes"]):
            physical.append(shard)
            continue
        if not keep:
            continue
        names = {str(e["seed"]) + ".tar" for e in keep}
        with tempfile.TemporaryDirectory(dir=root / "staging") as tmp:
            source = Path(tmp) / "source.zst"
            with source.open("wb") as f:
                for chunk in vol.read_file(shard["path"]):
                    f.write(chunk)
            if digest(source) != shard["sha256"]:
                raise ValueError("Boundary source digest mismatch")
            out = Path(tmp) / "boundary.tar.zst"
            with (
                out.open("wb") as f,
                subprocess.Popen(
                    ["zstd", "-dc", str(source)], stdout=subprocess.PIPE
                ) as dec,
                subprocess.Popen(
                    ["zstd", "-q", "-3", "--long=25", "-c"],
                    stdin=subprocess.PIPE,
                    stdout=f,
                ) as enc,
            ):
                with (
                    tarfile.open(fileobj=dec.stdout, mode="r|") as a,
                    tarfile.open(fileobj=enc.stdin, mode="w|") as b,
                ):
                    for member in a:
                        if member.name in names:
                            b.addfile(member, a.extractfile(member))
                            names.remove(member.name)
                dec.stdout.read()
                enc.stdin.close()
                if enc.wait() or dec.wait() or names:
                    raise ValueError("Incomplete boundary shard")
            sha = digest(out)
            path = f"{PREFIX}/shards/{sha}.tar.zst"
            upload(vol, out, path)
            physical.append(
                {
                    "path": path,
                    "sha256": sha,
                    "bytes": out.stat().st_size,
                    "episodes": keep,
                }
            )
    doc["shards"] = physical
    doc["frozen_from"] = digest(milestone)
    doc["fit_limit"] = 300
    eps = [e for sh in physical for e in sh["episodes"]]
    train = {e["seed"] for e in eps if e["split"] == "train"}
    if (
        train != allowed
        or len(eps) != 312
        or len({e["initial_hash"] for e in eps}) != 312
    ):
        raise ValueError("Frozen archive membership mismatch")
    out = stop / "fit-300-index.json"
    dump(out, doc)
    sha = digest(out)
    path = f"{PREFIX}/indexes/{sha}.json"
    upload(vol, out, path)
    tmp = root / "staging" / "fit-only.json"
    tmp.write_bytes(out.read_bytes())
    os.replace(tmp, root / "index.json")
    latest = {
        "volume": VOLUME,
        "path": path,
        "sha256": sha,
        "train_counts": doc["train_counts"],
    }
    dump(root / "latest.json", latest)
    dump(stop / "fit-300.json", latest)
    print(latest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    freeze(p.parse_args().root)
