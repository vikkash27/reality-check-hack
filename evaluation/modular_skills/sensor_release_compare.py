"""Pair complete sensor release attempts by physics and every reset JPEG."""

import argparse
from collections import Counter
from pathlib import Path

from .coverage_batch import metrics, read, save
from .coverage_compare import match_status


def load(path):
    run = read(path / "run.json")
    rows = {}
    for panel, task, seed, _profile in run["cases"]:
        row_path = path / f"{panel}-{task}-{seed}.json"
        if row_path.is_file():
            rows[(panel, task, seed)] = read(row_path)
    return run, rows


def compare(reference_dir, candidate_dir):
    reference, before = load(reference_dir)
    candidate, after = load(candidate_dir)
    if (
        reference["release_bank_sha256"] != candidate["release_bank_sha256"]
        or reference["cases"] != candidate["cases"]
        or reference["harness_sha256"]["coverage.py"]
        != candidate["harness_sha256"]["coverage.py"]
    ):
        raise ValueError("Paired runs do not share the sealed bank and harness")
    output = {
        "release_bank_sha256": reference["release_bank_sha256"],
        "reference_revision": reference["source"]["revision"],
        "candidate_revision": candidate["source"]["revision"],
        "renderer_pairing_fields": [
            "initial_state_sha256",
            "room",
            "instruction",
            "target_parts",
            "reset_view_sha256",
        ],
        "panels": {},
    }
    for panel in ("public", "held_out"):
        planned = [
            (p, task, seed)
            for p, task, seed, _profile in reference["cases"]
            if p == panel
        ]
        baseline_rows = [before[key] for key in planned if key in before]
        candidate_rows = [after[key] for key in planned if key in after]
        matched = 0
        mismatch = Counter()
        transition = Counter()
        for key in planned:
            if key not in before or key not in after:
                continue
            left, right = before[key], after[key]
            missing, changed = match_status(left, right, entrant=True)
            if missing or changed:
                mismatch.update([*(f"missing:{x}" for x in missing), *changed])
            else:
                matched += 1
                transition[f"{left['status']}->{right['status']}"] += 1
        output["panels"][panel] = {
            "scheduled": len(planned),
            "strict_pairs": matched,
            "mismatch_fields": dict(mismatch),
            "strict_transitions": dict(transition),
            "reference": metrics(baseline_rows),
            "candidate": metrics(candidate_rows),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output file")
    save(args.out, compare(args.reference, args.candidate))


if __name__ == "__main__":
    main()
