"""Publish a content-addressed prefix only after the bytes have returned from Modal."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import tarfile
import time
from collections import Counter
from pathlib import Path

import modal

from .protocol import PACK, QUOTAS, STOCK

VOLUME = "reality-check-flux3-pilot"
PREFIX = "datasets/scale-public/v1"


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def upload(volume, path, remote):
    try:
        with volume.batch_upload() as batch:
            batch.put_file(path, remote)
    except FileExistsError:
        pass
    h = hashlib.sha256()
    for block in volume.read_file(remote):
        h.update(block)
    if h.hexdigest() != digest(path):
        raise ValueError("Modal readback mismatch: " + remote)


def counts(shards):
    return Counter(
        ep["family"]
        for shard in shards
        for ep in shard["episodes"]
        if ep["split"] == "train"
    )


def publish_index(root, volume, doc):
    checkpoint = root / "staging" / "index.json"
    doc["train_counts"] = dict(counts(doc["shards"]))
    dump(checkpoint, doc)
    index_sha = digest(checkpoint)
    index_path = f"{PREFIX}/indexes/{index_sha}.json"
    upload(volume, checkpoint, index_path)
    os.replace(checkpoint, root / "index.json")
    dump(
        root / "latest.json",
        {
            "volume": VOLUME,
            "path": index_path,
            "sha256": index_sha,
            "train_counts": doc["train_counts"],
        },
    )
    print(len(doc["shards"]), index_sha, doc["train_counts"], flush=True)


def import_cloud(root, volume, doc, known, hashes):
    receipts = doc.setdefault("cloud_jobs", {})
    for path in sorted((root / "cloud").glob("*/*.ready.json")):
        lease = path.name.removesuffix(".ready.json")
        if lease in receipts:
            continue
        wire = json.loads(path.read_text())
        result = wire["receipt"]
        raw = (json.dumps(result, sort_keys=True) + "\n").encode()
        if (
            hashlib.sha256(raw).hexdigest() != wire["sha256"]
            or result["lease"] != lease
        ):
            raise ValueError("Cloud receipt identity mismatch")
        shard = result["shard"]
        if shard:
            for ep in shard["episodes"]:
                if ep["seed"] in known or ep["initial_hash"] in hashes:
                    raise ValueError("Cloud reset overlaps published corpus")
                known.add(ep["seed"])
                hashes.add(ep["initial_hash"])
            doc["shards"].append(shard)
        receipts[lease] = {k: wire[k] for k in ("path", "sha256")}
        for m in result["attempts"]:
            dest = root / "ledger" / (str(m["seed"]) + ".json")
            if dest.exists() and json.loads(dest.read_text()) != m:
                raise ValueError("Conflicting cloud attempt")
            dump(dest, m)
        publish_index(root, volume, doc)


def run(root):
    from .protocol import require_active

    require_active(root)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    index = root / "index.json"
    if index.exists():
        doc = json.loads(index.read_text())
    else:
        doc = {
            "version": 1,
            "volume": VOLUME,
            "environment": "main",
            "stock": STOCK,
            "pack": PACK,
            "shards": [],
        }
    known = {ep["seed"] for s in doc["shards"] for ep in s["episodes"]}
    hashes = {ep["initial_hash"] for s in doc["shards"] for ep in s["episodes"]}
    while True:
        import_cloud(root, volume, doc, known, hashes)
        # Recovery for a crash after index publication but before pending cleanup.
        for seed in known:
            (root / "pending" / f"{seed}.tar").unlink(missing_ok=True)
        pending = sorted(
            (root / "pending").glob("*.tar"), key=lambda p: p.stat().st_mtime_ns
        )
        want = 8 if not known else 12
        selected = [
            p for p in pending if (root / "ledger" / (p.stem + ".json")).exists()
        ]
        if len(selected) < want:
            ready = Counter()
            for p in selected:
                ep = json.loads((root / "ledger" / (p.stem + ".json")).read_text())
                if ep["split"] == "train":
                    ready[ep["family"]] += 1
            if counts(doc["shards"]) + ready != Counter(QUOTAS):
                time.sleep(1)
                continue
            if not selected:
                return
        selected = selected[:want]
        episodes = []
        archive = root / "staging" / "upload.tar.zst"
        with (
            archive.open("wb") as f,
            subprocess.Popen(
                ["zstd", "-q", "-3", "--long=25", "-c"], stdin=subprocess.PIPE, stdout=f
            ) as z,
        ):
            with tarfile.open(fileobj=z.stdin, mode="w|") as tar:
                for path in selected:
                    ep = json.loads(
                        (root / "ledger" / (path.stem + ".json")).read_text()
                    )
                    if (
                        not ep["admitted"]
                        or not ep["replayed"]
                        or ep["initial_hash"] in hashes
                    ):
                        raise ValueError("Invalid or duplicate episode " + path.stem)
                    hashes.add(ep["initial_hash"])
                    episodes.append(
                        {
                            k: ep[k]
                            for k in (
                                "seed",
                                "split",
                                "family",
                                "room",
                                "parent",
                                "initial_hash",
                                "steps",
                                "trajectory_sha256",
                            )
                        }
                    )
                    tar.add(path, arcname=path.name)
            z.stdin.close()
            if z.wait():
                raise OSError("zstd failed")
        sha = digest(archive)
        remote = f"{PREFIX}/shards/{sha}.tar.zst"
        upload(volume, archive, remote)
        doc["shards"].append(
            {
                "path": remote,
                "sha256": sha,
                "bytes": archive.stat().st_size,
                "episodes": episodes,
            }
        )
        publish_index(root, volume, doc)
        for ep in episodes:
            known.add(ep["seed"])
        archive.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    with (root / "publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root)
