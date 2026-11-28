"""Run each predeclared fit and benchmark as immutable published quotas arrive."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

MILESTONES = {100: (34, 33, 33), 300: (100, 100, 100), 1000: (334, 333, 333)}


def go(work, source, train_python, sim_python, device, workers, start_at):
    for n, quotas in MILESTONES.items():
        if n < start_at:
            continue
        index = work / f"index-{n}.json"
        fit = work / f"fit-{n}"
        while not index.exists():
            data = source.read_bytes()
            doc = json.loads(data)
            if all(
                doc["train_counts"].get(k, 0) >= q
                for k, q in zip(("bolt", "washer", "fixture"), quotas)
            ):
                tmp = index.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(index)
                break
            time.sleep(10)
        snapshot = json.loads(index.read_bytes())
        while not all(
            (work / "cache" / (s["sha256"] + ".json")).exists()
            for s in snapshot["shards"]
        ):
            time.sleep(5)
        if not (fit / "fit.json").exists():
            temporary = work / f"building-{n}-{os.getpid()}"
            subprocess.run(
                [
                    train_python,
                    "-m",
                    "training.scale_public_fit.fit",
                    str(index),
                    str(work / "cache"),
                    str(work / "stem.json"),
                    str(temporary),
                    str(n),
                    "--device",
                    device,
                ],
                check=True,
            )
            temporary.rename(fit)
        print("Frozen", n, flush=True)
        subprocess.run(
            [
                sim_python,
                "-m",
                "evaluation.scale_public_fit.selftest",
                str(fit),
                str(work / f"selftest-{n}.log"),
            ],
            check=True,
        )
        for panel in ("development", "sealed") if n == 1000 else ("development",):
            subprocess.run(
                [
                    sim_python,
                    "-m",
                    "evaluation.scale_public_fit.runner",
                    panel,
                    str(fit),
                    str(work / f"{panel}-{n}"),
                    str(work / "src/data_pipeline"),
                    "--workers",
                    str(workers),
                ],
                check=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("train_python")
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--start-at", type=int, choices=tuple(MILESTONES), default=100)
    a = p.parse_args()
    go(a.work, a.index, a.train_python, sys.executable, a.device, a.workers, a.start_at)
