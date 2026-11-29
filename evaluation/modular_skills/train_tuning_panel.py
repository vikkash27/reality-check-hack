"""Run one sealed, distinct-seed exact-geometry tuning panel on train_v1 only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from . import coverage
from .coverage_batch import read, save
from .exact_pose_diagnostic import run_case, summarize


def evaluate_parent(parent, source, pack, bundle, capture_contacts):
    task, seed = parent["task_id"], parent["seed"]
    if capture_contacts:
        from .exact_contact_trace import run_contact_case

        return run_contact_case(task, source, pack, bundle, seed)
    return run_case(task, source, pack, bundle, False, seed, "train")


def main():
    from data_pipeline.modular_coverage.selection import training_parents

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument(
        "--bundle", type=Path, default=coverage.ROOT / "configs/modular_coverage"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--capture-contacts", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("Expected one to eight workers")
    pack, bundle, source = (p.resolve() for p in (args.pack, args.bundle, args.source))
    coverage.verify_pack(pack / "engine", bundle)
    bank = read(args.manifest)
    if (
        bank["schema"] != "modular-train-tuning-panel-v1"
        or coverage.sha(bundle / "manifest.json") != bank["coverage_manifest_sha256"]
        or coverage.sha(pack / "runner/rc_runner/motion.py")
        != bank["runner_motion_sha256"]
    ):
        parser.error("Tuning panel source bank does not match this runtime")
    parents = bank["parents"]
    if len(parents) < 60 or len({p["seed"] for p in parents}) != len(parents):
        parser.error("Expected at least 60 globally distinct canonical train seeds")
    excluded = set(bank["excluded_release_seeds"])
    for parent in parents:
        canonical = training_parents(
            bundle,
            pack / "engine",
            parent["task_id"],
            parent["profile"],
            1,
            parent["raw_seed_offset"],
        )[0]
        if (
            parent != canonical
            or parent["seed"] in excluded
            or parent["profile"] != "eval"
        ):
            parser.error("Bank contains an unapproved training parent")
    source_files = coverage.file_hashes(source, "*.py")
    if bank.get("candidate_sources"):
        pinned = [
            value["files_sha256"]
            for value in bank["candidate_sources"].values()
            if value["revision"] == args.revision
        ]
        if len(pinned) != 1 or pinned[0] != source_files:
            parser.error("Control source differs from preregistered revision bytes")
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "run.json",
        {
            "mode": bank["mode"],
            "revision": args.revision,
            "source_files_sha256": source_files,
            "manifest_sha256": coverage.sha(args.manifest),
            "planned": len(parents),
            "capture_contacts": args.capture_contacts,
        },
    )
    rows = []
    with TemporaryDirectory() as directory:
        isolated_bundle = Path(directory)
        (isolated_bundle / "packs").mkdir()
        # The existing exact-scene engine interface receives the training pack only.
        (isolated_bundle / "packs/coverage").symlink_to(
            bundle / "packs/train_v1", target_is_directory=True
        )
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {
                pool.submit(
                    evaluate_parent,
                    parent,
                    source,
                    pack,
                    isolated_bundle,
                    args.capture_contacts,
                ): parent
                for parent in parents
            }
            for future in as_completed(jobs):
                row, parent = future.result(), jobs[future]
                if row.get("room") and row["room"] != parent["room"]:
                    raise ValueError(
                        "Training reset room differs from canonical planned parent"
                    )
                rows.append(row)
                case_name = f"{row['task']}-{row['seed']}.json"
                save(args.out / case_name, row)
                save(args.out / "summary.json", summarize(rows, len(parents)))
                print(
                    json.dumps(
                        {
                            k: row.get(k)
                            for k in (
                                "task",
                                "seed",
                                "steps",
                                "failure_category",
                                "end_reason",
                            )
                        }
                    ),
                    flush=True,
                )
    print(json.dumps(summarize(rows, len(parents))), flush=True)


if __name__ == "__main__":
    main()
