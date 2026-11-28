"""Bind the completed fallback evaluation to its separate native-geometry audit."""

import argparse
import json
from collections import Counter
from pathlib import Path

from training.playground_fit_data import sha256


def write_receipt(suite, asset_audit):
    report = json.loads((suite / "report.json").read_text())
    source = json.loads(asset_audit.read_text())
    if report["training_windows"] or source["training_windows"]:
        raise ValueError("Expected evaluation-only inputs")
    totals = {}
    for layout in report["layouts"]:
        split = layout["split"]
        counts = totals.setdefault(split, Counter())
        counts["layouts"] += 1
        counts["prepared"] += int(layout["setup"]["prepared"])
        for trial in layout["outcomes"]:
            counts[trial["mode"] + "_attempted"] += 1
            counts[trial["mode"] + "_passed"] += int(trial["success"])
    evidence = {
        "report_sha256": sha256(suite / "report.json"),
        "isolation_sha256": sha256(suite / "isolation.json"),
        "asset_audit": {"path": str(asset_audit), "sha256": sha256(asset_audit)},
        "setup": "Common physically executed prelude; each scored baseline reset must match its layout's handoff_hash.",
        "physical_goal": "Keep the bolt seated and place the matching nut in its separate hex pocket.",
        "learned_checkpoint_runs": 0,
        "training_windows": 0,
        "counts": totals,
    }
    with (suite / "evidence.json").open("x") as file:
        json.dump(evidence, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("asset_audit", type=Path)
    args = parser.parse_args()
    write_receipt(args.suite, args.asset_audit)
