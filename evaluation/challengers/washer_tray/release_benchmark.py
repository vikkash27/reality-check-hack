"""Run a prepared tray candidate in an isolated native participant engine."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

from data_pipeline.sim import engine
from evaluation.challengers.fixture.benchmark import trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    source = args.policy.resolve()
    sys.path.insert(0, str(source))
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    entry = json.loads((source / "manifest.json").read_text())["entry_point"]
    module, name = entry.split(":")
    policy_class = getattr(importlib.import_module(module), name)
    eng = engine.load(args.engine)
    report = {
        "protocol": "native-public-tray-release-v1",
        "runtime": engine.provenance(eng),
        "entry_point": entry,
        "source_sha256": {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(source.rglob("*.py"))
        },
        "weights_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(args.weights.iterdir()) if p.is_file()
        },
        "max_steps": 1200,
        "episodes": [],
    }
    env = eng.TabletopEnv("bolt_to_tray")
    try:
        for seed in args.seeds:
            policy = policy_class()
            policy.load()
            row = trial(eng, env, policy, seed, 1200)
            report["episodes"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(seed, row["success"], row["score"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
