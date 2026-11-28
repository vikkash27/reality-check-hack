"""Verify pairing, provenance and complete terminal accounting for the DEX-10 panel."""

import argparse
import json
from pathlib import Path

BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
CANDIDATE = "c0e6445480d16ca1310c7e282e6b905e0245e746"
TRAY = {861400, 934216, 934218, 934217, 935604, 935606}
SHARED = (
    "seed",
    "condition",
    "room",
    "target",
    "instruction",
    "initial_state",
    "initial_images",
    "injected_steps",
)


def collect(directory):
    keys = {
        (seed, condition)
        for seed in TRAY
        for condition in ("clean", "miss", "ambiguous")
    }
    keys.update({(831521, "fixture"), (934217, "seated")})
    report = dict(
        input="b53b91fca9254a34f7662fe79738d073516f79d0",
        baseline=BASE,
        candidate=CANDIDATE,
        source_hash={},
        pairs=[],
    )
    for seed, condition in sorted(keys):
        pair = {}
        for arm in ("baseline", "candidate"):
            row = json.loads((directory / arm / f"{seed}-{condition}.json").read_text())
            assert (row["seed"], row["condition"]) == (seed, condition)
            for field in SHARED:
                value = row.pop(field)
                assert pair.setdefault(field, value) == value
            provenance = row.pop("engine")
            provenance.pop("engine_dir")
            assert report.setdefault("engine", provenance) == provenance
            calibration = row.pop("calibration")
            assert (
                report.setdefault("calibration_npz_sha256", calibration) == calibration
            )
            code = row.pop("source_hash")
            assert report["source_hash"].setdefault(arm, code) == code
            assert row["end"] in {
                "done",
                "step_limit",
                "act_budget_exceeded",
                "protective_stop",
            }
            assert row["success"] == (row["end"] == "done")
            assert row["end"] != "step_limit" or row["steps"] == 1200
            pair[arm] = row
        baseline, candidate = pair["baseline"], pair["candidate"]
        if condition in ("clean", "seated", "fixture") or pair["target"] == "washer":
            assert baseline["actions"] == candidate["actions"]
            assert baseline["applied_commands"] == candidate["applied_commands"]
        assert not baseline["success"] or candidate["success"]
        report["pairs"].append(pair)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = collect(args.directory)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(len(report["pairs"]), "verified pairs")
