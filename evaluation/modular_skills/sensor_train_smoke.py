"""Run an observation-only entrant on canonical authored train_v1 parents."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from . import coverage
from .coverage_batch import save


def run_parent(parent, pack, bundle, source, weights, policy_python, entry_point):
    options = SimpleNamespace(
        expert=None,
        policy=source,
        weights=weights,
        entry_point=entry_point,
        policy_python=policy_python,
        engine=pack / "engine",
        sdk_path=pack / "starter/rc_sdk",
        bundle=bundle,
        panel="coverage",
        profile=parent["profile"],
        cap=1200,
        trace_actions=True,
    )
    coverage.init_worker(options)
    from rc_engine.packs import load_packs
    from rc_engine.tasks import Catalog

    catalog = Catalog()
    load_packs(bundle / "packs/train_v1", catalog)
    context = coverage._CONTEXT
    coverage._CONTEXT = (context[0], context[1], catalog, *context[3:])
    row = coverage.run_case((parent["task_id"], parent["seed"]))
    if row.get("room") and row["room"] != parent["room"]:
        raise ValueError("Measured train scene does not match its registered parent")
    return row


def main():
    from data_pipeline.modular_coverage.selection import training_parents

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument(
        "--bundle", type=Path, default=coverage.ROOT / "configs/modular_coverage"
    )
    parser.add_argument("--capsule", type=Path, required=True)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= len(set(args.task)) == len(args.task) <= 2:
        parser.error("This smoke permits one or two distinct train tasks")
    os.environ.update(RC_SAFETY_STOP="enforce", RC_RENDER_OFFSAMPLES="0")
    coverage.verify_pack(args.pack / "engine", args.bundle)
    root = args.capsule.resolve()
    source, weights = root / "participant", root / "weights"
    manifest = json.loads((source / "manifest.json").read_text())
    if (manifest["schema_version"], manifest["contract"]) != (3, "v0"):
        parser.error("Expected an explicit schema-3 contestant entry point")
    parents = [
        training_parents(
            args.bundle, args.pack / "engine", task, "eval", 1, args.seed_offset
        )[0]
        for task in args.task
    ]
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "run.json",
        {
            "source_sha256": coverage.file_hashes(source),
            "weights_sha256": coverage.file_hashes(weights),
            "source_receipt_sha256": coverage.sha(root / "receipt.json"),
            "mode": "observation_only_train_smoke",
            "entry_point": manifest["entry_point"],
            "parents": parents,
        },
    )
    rows = []
    with ProcessPoolExecutor(max_workers=len(parents)) as pool:
        futures = [
            pool.submit(
                run_parent,
                parent,
                args.pack,
                args.bundle,
                source,
                weights,
                args.policy_python,
                manifest["entry_point"],
            )
            for parent in parents
        ]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            save(args.out / f"{row['task']}-{row['seed']}.json", row)
            print(
                json.dumps(
                    {
                        key: row.get(key)
                        for key in ("task", "seed", "status", "steps", "error")
                    }
                ),
                flush=True,
            )
    save(args.out / "summary.json", coverage.summarize(rows))
    print(json.dumps(coverage.summarize(rows)), flush=True)


if __name__ == "__main__":
    main()
