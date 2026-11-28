"""Freeze exact 100, 300 and 1,000-parent releases in private storage."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import modal

from .publish import PREFIX, VOLUME, digest, dump, upload


def run(root):
    from .protocol import require_active

    require_active(root)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    folder = root / "milestones"
    folder.mkdir(exist_ok=True)
    for n in (100, 300, 1000):
        receipt = folder / f"{n}.json"
        if receipt.exists():
            continue
        while True:
            src = json.loads((root / "index.json").read_text())
            parents = [
                ep
                for shard in src["shards"]
                for ep in shard["episodes"]
                if ep["split"] == "train"
            ]
            if len(parents) >= n:
                break
            time.sleep(2)
        selected = parents[:n]
        src["selected_train_seeds"] = [r["seed"] for r in selected]
        src["train_counts"] = dict(Counter(r["family"] for r in selected))
        local = folder / f"index-{n}.json"
        dump(local, src)
        sha = digest(local)
        remote = f"{PREFIX}/indexes/{sha}.json"
        upload(volume, local, remote)
        dump(
            receipt,
            {"train": n, "path": remote, "sha256": sha, "counts": src["train_counts"]},
        )
        print(receipt.read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
