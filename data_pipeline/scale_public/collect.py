"""Collect in small waves with recoverable per-seed outcomes and bounded scratch."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from pathlib import Path
import time

from .episode import one
from .protocol import FAMILIES, QUOTAS, case


def collect(root, workers):
    seen = Counter()
    accepted = Counter()
    for path in sorted((root / "ledger").glob("*.json")):
        m = json.loads(path.read_text())
        group = m["split"], m["family"]
        seen[group] = max(seen[group], m["ordinal"] + 1)
        accepted[group] += m["admitted"]
    plan = [(s, f) for s in ("validation", "train") for f in FAMILIES]
    with ProcessPoolExecutor(workers) as pool:
        while True:
            jobs = []
            for group in plan:
                split, family = group
                target = QUOTAS[family] if split == "train" else 4
                count = min(target - accepted[group], max(1, workers // 3))
                for i in range(count):
                    ordinal = seen[group] + i
                    jobs.append(case(family, ordinal, split))
            if not jobs:
                break
            while (
                sum(
                    p.stat().st_size
                    for p in (root / "pending").glob("*.tar")
                    if p.exists()
                )
                > 430 * 1024**2
            ):
                time.sleep(2)
            for data in pool.map(one, jobs, [root] * len(jobs)):
                group = data["split"], data["family"]
                seen[group] = max(seen[group], data["ordinal"] + 1)
                accepted[group] += data["admitted"]
                print(
                    data["seed"],
                    *group,
                    data["success"],
                    round(data["seconds"], 1),
                    "accepted",
                    dict(accepted),
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = p.parse_args()
    with (args.root / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args.root, args.workers)


if __name__ == "__main__":
    main()
