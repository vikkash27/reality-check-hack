"""Create relocatable, immutable trainer inputs and a separate evaluator ledger."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.sim import engine
from training.playground_fit_data import sha256
from training.transfer_fit_data import read, validate
from .collect import verify_inputs, write
from .protocol import BASE, HERE, TEACHER, cases


def routing(instruction):
    """Coarse route from participant-visible language. Geometry comes from current/goal RGB."""
    words = set(instruction.lower().rstrip(".").split())
    if "nut" in words and "bolt" in words and "hole" in words:
        return "fixture"
    if "tray" in words:
        if "washer" in words:
            return "washer_to_tray"
        if "bolt" in words:
            return "bolt_to_tray"
    return "unknown"


def publish(root, batch, name):
    output = root / name
    if output.exists():
        ready = json.loads((output / "READY.json").read_text())
        if sha256(output / "manifest.json") != ready["manifest_sha256"]:
            raise ValueError(f"Existing manifest changed: {output}")
        return
    allowed = {
        (c["seed"], c["variant"]): c
        for arm in ("train", "validation")
        for c in cases(arm)
    }
    sealed = {c["seed"] for c in cases("sealed")}
    rows, ledger, hashes = [], [], set()
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        for case in batch:
            seed, variant = case["seed"], case["variant"]
            if seed in sealed or case != allowed.get((seed, variant)):
                raise ValueError(f"Unplanned episode {case}")
            folder = root / "episodes" / f"{seed}-{variant}"
            ep = json.loads((folder / "episode.json").read_text())
            windows = json.loads((folder / "windows.json").read_text())
            if ep["steps"]:
                if not ep["replayed"] or ep["initial_hash"] in hashes:
                    raise ValueError("Replay or reset independence check failed")
                hashes.add(ep["initial_hash"])
                if ep["trajectory_sha256"] != sha256(folder / "trajectory.npz"):
                    raise ValueError("Trajectory digest changed")
            if windows and (not ep["success"] or ep["protective_stop"]):
                raise ValueError("Ineligible trajectory")
            ledger.append(dict(**ep, windows=len(windows)))
            if not windows:
                continue
            with np.load(folder / "trajectory.npz", allow_pickle=False) as tr:
                action = tr["action"].astype("float32")
                state = tr["state"].astype("float32")
            for row in windows:
                fn = row["file"]
                if Path(fn).name != fn or sha256(folder / fn) != row["sha256"]:
                    raise ValueError(f"Window integrity failed: {fn}")
                if any(row[k] != v for k, v in case.items()):
                    raise ValueError(f"Case mismatch: {fn}")
                t = row["frame"]
                with np.load(folder / fn, allow_pickle=False) as item:
                    validate(item)
                    if (
                        item["action"].tobytes() != action[t : t + 16].tobytes()
                        or item["state"].tobytes() != state[t].tobytes()
                    ):
                        raise ValueError(f"Window bytes diverged: {fn}")
                os.link(folder / fn, stage / fn)
                rows.append(dict(**row, route=routing(row["instruction"])))
        report = engine.provenance(engine.load())
        report.pop("engine_dir")
        pins = verify_inputs()
        source = dict(
            base=BASE,
            teacher=TEACHER,
            weights=pins,
            engine=report,
            protocol_sha256=sha256(HERE / "protocol.py"),
            collector_sha256=sha256(HERE / "collect.py"),
            publisher_sha256=sha256(HERE / "publish.py"),
            episodes={
                f"{e['parent']}/{e['variant']}": {
                    k: e.get(k)
                    for k in (
                        "parent",
                        "seed",
                        "room",
                        "split",
                        "initial_hash",
                        "success",
                        "steps",
                        "score",
                        "replayed",
                        "protective_stop",
                        "rejection",
                        "trajectory_sha256",
                        "windows",
                    )
                }
                for e in ledger
            },
        )
        write(stage / "offline.json", ledger)
        source["offline_sha256"] = sha256(stage / "offline.json")
        write(stage / "manifest.json", dict(source=source, windows=rows))
        digest = sha256(stage / "manifest.json")
        write(
            stage / "READY.json",
            dict(
                manifest_sha256=digest,
                windows=len(rows),
                episodes=len(ledger),
                by_split=dict(Counter(r["split"] for r in rows)),
            ),
        )
        stage.rename(output)
    print("READY", output, len(rows), digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--shards", type=int, choices=range(1, 13), default=12)
    a = p.parse_args()
    batch = [
        c
        for arm in ("train", "validation")
        for c in cases(arm)
        if c["shard"] < a.shards
    ]
    name = f"combined-{a.shards:02}"
    publish(a.output, batch, name)
    rows, _, _ = read([a.output / name])
    print("FLUX loader read", len(rows), "windows")
