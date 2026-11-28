"""Build a bounded full-resolution, 16-action native transformer panel without upsampling the CPU cache."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np


def prepare(index, loader, fit, out):
    sys.path.insert(0, str(loader))
    from scale_public import load

    doc = load.index(str(index))
    wanted = set(json.loads(fit.read_bytes())["parents"])
    if len(wanted) != 100:
        raise ValueError("native check expects the nested 100-parent train set")
    held = []
    for family in ("bolt", "washer", "fixture"):
        held.extend(
            [
                e["seed"]
                for s in doc["shards"]
                for e in s["episodes"]
                if e["family"] == family and e["split"] == "validation"
            ][:2]
        )
    if len(held) != 6 or wanted.intersection(held):
        raise ValueError("invalid validation panel")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for shard in doc["shards"]:
            eps = {
                str(e["seed"]) + ".tar": e
                for e in shard["episodes"]
                if e["seed"] in wanted.union(held)
            }
            if not eps:
                continue
            with load.get(shard["path"], shard["sha256"]) as path:
                with subprocess.Popen(
                    ["zstd", "-dc", str(path)], stdout=subprocess.PIPE
                ) as proc:
                    with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                        for member in tar:
                            if member.name not in eps:
                                continue
                            ep = eps.pop(member.name)
                            windows = list(
                                load.episode_windows(tar.extractfile(member), ep, 4)
                            )
                            # Sample early through late, with deterministic parent-specific call index.
                            pick = int(
                                hashlib.sha256(ep["parent"].encode()).hexdigest()[:8],
                                16,
                            ) % len(windows)
                            row, arr = windows[pick]
                            if row["variant"] != "clean" or (
                                row["split"] == "train"
                            ) != (ep["seed"] in wanted):
                                raise ValueError("native panel admission mismatch")
                            name = str(ep["seed"]) + ".npz"
                            f = root / name
                            np.savez_compressed(f, **arr)
                            rows.append(
                                dict(
                                    row,
                                    file=name,
                                    sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                                    panel="scale-public",
                                    shard=shard["sha256"],
                                )
                            )
                    proc.stdout.read()
                    if proc.wait() or eps:
                        raise ValueError("incomplete shard")
            print("Native panel", len(rows), flush=True)
        if len(rows) != 106 or {r["seed"] for r in rows} != wanted.union(held):
            raise ValueError("missing independent parents")
        manifest = dict(
            source=dict(index_sha256=hashlib.sha256(index.read_bytes()).hexdigest()),
            windows=rows,
        )
        (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
        with tarfile.open(out, "x") as tar:
            for f in sorted(root.iterdir()):
                tar.add(f, arcname=f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "loader", "fit", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    prepare(a.index, a.loader, a.fit, a.out)
