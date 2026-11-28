"""Audit first, middle and last full windows of every physically replayed episode, from Modal."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from .load import index, shard_windows
from .protocol import QUOTAS


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--follow", action="store_true")
    a = cli.parse_args()
    folder = a.root / "readback"
    folder.mkdir(exist_ok=True)
    while True:
        doc = index(str(a.root / "index.json"))
        for shard in doc["shards"]:
            receipt = folder / (shard["sha256"] + ".json")
            if receipt.exists():
                continue
            counts = Counter()
            for row, arrays in shard_windows(shard, split=None, per_episode=3):
                counts[row["seed"]] += 1
            if set(counts) != {ep["seed"] for ep in shard["episodes"]}:
                raise ValueError("Remote loader missed an archived episode")
            tmp = receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(counts), sort_keys=True))
            tmp.replace(receipt)
            print(shard["sha256"], len(counts), sum(counts.values()), flush=True)
        if (
            not a.follow
            or (a.root / "COLLECTION_STOPPED.json").exists()
            or doc["train_counts"] == QUOTAS
        ):
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
