"""Score preregistered authored/public cases using RGB wire observations only."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from . import coverage
from .coverage_batch import metrics, read, save


def run_case(case, options):
    options = SimpleNamespace(**options)
    panel, task, seed, profile = case
    options.panel = "public" if panel == "public" else "coverage"
    options.profile = profile
    coverage.init_worker(options)
    return dict(coverage.run_case((task, seed)), panel=panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument(
        "--bundle", type=Path, default=coverage.ROOT / "configs/modular_coverage"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--candidate-pin", type=Path)
    parser.add_argument("--stage", choices=("full", "public"), default="full")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("Expected one to eight workers")
    os.environ.update(
        RC_SAFETY_STOP="enforce",
        RC_RENDER_OFFSAMPLES="0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    pack, bundle = args.pack.resolve(), args.bundle.resolve()
    coverage.verify_pack(pack / "engine", bundle)
    gate = read(args.manifest)
    if (
        gate["schema"] != "modular-sensor-release-gate-v1"
        or coverage.sha(bundle / "manifest.json") != gate["coverage_manifest_sha256"]
        or coverage.sha(pack / "runner/rc_runner/motion.py")
        != gate["runner_motion_sha256"]
    ):
        parser.error(
            "Runtime or coverage manifest differs from the sealed release bank"
        )
    if args.candidate_pin:
        pin = read(args.candidate_pin)
        if (
            pin["schema"] != "modular-sensor-candidate-pin-v1"
            or pin["release_bank_sha256"] != coverage.sha(args.manifest)
            or pin["candidate"] != args.candidate
        ):
            parser.error("Candidate pin does not bind this source and sealed bank")
        candidate = pin["source"]
    else:
        candidate = gate["candidates"][args.candidate]
    source = (args.source or Path(candidate["source"])).resolve()
    weights = (args.weights or Path(candidate["weights"])).resolve()
    if (
        coverage.file_hashes(source) != candidate["source_sha256"]
        or coverage.file_hashes(weights) != candidate["weights_sha256"]
    ):
        parser.error("Candidate source or weights differ from the sealed source")
    policy_manifest = read(source / "manifest.json")
    if (policy_manifest["schema_version"], policy_manifest["contract"]) != (3, "v0"):
        parser.error("Expected a schema-3 contestant entry point")
    cases = [
        (row["panel"], row["task"], row["seed"], row["profile"])
        for row in gate["cases"]
    ]
    if len(cases) != 28 or len(set(cases)) != 28:
        parser.error("Expected exactly 20 held-out and eight public cases")
    cases.sort(key=lambda case: case[0] != "public")
    selected = [case for case in cases if args.stage == "full" or case[0] == "public"]
    options = {
        "expert": None,
        "policy": source,
        "weights": weights,
        "entry_point": policy_manifest["entry_point"],
        "policy_python": args.policy_python.absolute(),
        "engine": pack / "engine",
        "sdk_path": pack / "starter/rc_sdk",
        "bundle": bundle,
        "cap": gate["max_steps"],
        "trace_actions": True,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "run.json",
        {
            "candidate": args.candidate,
            "source": candidate,
            "mode": gate["mode"],
            "release_bank_sha256": coverage.sha(args.manifest),
            "cases": cases,
            "stage": args.stage,
            "candidate_pin_sha256": coverage.sha(args.candidate_pin)
            if args.candidate_pin
            else None,
            "safety": "enforce",
            "max_steps": gate["max_steps"],
            "harness_sha256": {
                path.name: coverage.sha(path)
                for path in (Path(__file__), Path(coverage.__file__))
            },
        },
    )
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case, case, options): case for case in selected}
        for future in as_completed(jobs):
            row = future.result()
            rows.append(row)
            name = f"{row['panel']}-{row['task']}-{row['seed']}"
            save(args.out / (name + ".json"), row)
            print(
                json.dumps(
                    {
                        key: row.get(key)
                        for key in (
                            "panel",
                            "task",
                            "seed",
                            "status",
                            "steps",
                            "end_reason",
                        )
                    }
                ),
                flush=True,
            )
            panels = {
                panel: metrics([row for row in rows if row["panel"] == panel])
                for panel in ("public", "held_out")
            }
            limits = gate["release_thresholds"]
            all_complete = len(rows) == len(cases)
            passed = (
                all_complete
                and panels["public"]["success_over_attempted"]["numerator"]
                >= limits["public_successes"]
                and panels["held_out"]["success_over_attempted"]["numerator"]
                >= limits["fresh_held_out_successes"]
                and sum(result["protective_stops"] for result in panels.values())
                <= limits["protective_stops_allowed"]
            )
            public_admission = (
                panels["public"]["attempted"] == 8
                and panels["public"]["success_over_attempted"]["numerator"]
                >= limits["public_successes"]
                and panels["public"]["protective_stops"] == 0
            )
            summary = {
                "complete": len(rows),
                "scheduled": len(selected),
                "release_bank_cases": len(cases),
                "stage": args.stage,
                "public_admission": public_admission,
                "passed": passed,
                "panels": panels,
            }
            save(args.out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
