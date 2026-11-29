"""Compare two completed coverage harness runs using verified reset identities."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .coverage import mean_field, summarize

RESULT_FIELDS = ("status", "supported", "end_reason", "failure_code", "precision", "quality_limit",
                 "steps", "score", "last_phase", "protective_stop")


def read_run(path):
    setup = json.loads((path / "summary.json").read_text())
    cases = setup["case_config"]
    expected = {(task, seed) for task in cases["tasks"] for seed in cases["seeds"]}
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    indexed = {(row["task"], row["seed"]): row for row in rows}
    if set(indexed) != expected or len(rows) != len(expected) or len(rows) != cases["expected"]:
        raise ValueError(f"Incomplete or duplicate episode evidence at {path}")
    return setup, indexed


def check_compatibility(baseline, candidate, before_rows, after_rows, allow_subset):
    for key in ("protocol", "manifest_sha256", "coverage_pack_sha256"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Run mismatch in {key}")
    for key in ("engine_image_id", "motion_sha256", "mujoco"):
        if baseline["runtime"][key] != candidate["runtime"][key]:
            raise ValueError(f"Runtime mismatch in {key}")
    for key in ("panel", "profile", "safety", "max_steps"):
        if baseline["case_config"][key] != candidate["case_config"][key]:
            raise ValueError(f"Case mismatch in {key}")
    if baseline["controller"]["kind"] != candidate["controller"]["kind"]:
        raise ValueError("Compare offline experts and observation-only policies in separate reports")
    if not after_rows.keys() <= before_rows.keys() or (not allow_subset and before_rows.keys() != after_rows.keys()):
        raise ValueError("Case banks differ. Use --subset only for a candidate subset of the baseline.")


def match_status(before, after, entrant):
    required = ["initial_state_sha256", "room", "instruction", "target_parts"]
    if entrant:
        required.append("reset_view_sha256")
    absent = [key for key in required if before.get(key) is None or after.get(key) is None]
    mismatched = [key for key in required if key not in absent and before[key] != after[key]]
    return absent, mismatched


def compare(baseline, candidate, allow_subset=False):
    before, before_rows = read_run(baseline)
    after, after_rows = read_run(candidate)
    check_compatibility(before, after, before_rows, after_rows, allow_subset)
    entrant = before["controller"]["kind"] == "observation_only_policy"
    pairs = []
    for task, seed in sorted(after_rows):
        a, b = before_rows[task, seed], after_rows[task, seed]
        absent, mismatched = match_status(a, b, entrant)
        matched = not absent and not mismatched
        both_success = matched and a["success"] and b["success"]
        both_rolled = matched and (a["steps"] or 0) > 0 and (b["steps"] or 0) > 0
        pairs.append({
            "task": task, "seed": seed,
            "baseline": {k: a.get(k, a.get("precision_limit") if k == "quality_limit" else None) for k in RESULT_FIELDS},
            "candidate": {k: b.get(k, b.get("precision_limit") if k == "quality_limit" else None) for k in RESULT_FIELDS},
            "matched": matched, "missing_match_fields": absent, "changed_match_fields": mismatched,
            "precision_delta_both_success": b["precision"] - a["precision"] if both_success else None,
            "steps_delta_both_success": b["steps"] - a["steps"] if both_success else None,
            "steps_delta_both_rolled": b["steps"] - a["steps"] if both_rolled else None,
        })

    def comparison_summary(group):
        matched = [pair for pair in group if pair["matched"]]
        transitions = Counter(f'{r["baseline"]["status"]}->{r["candidate"]["status"]}' for r in matched)
        keys = [(r["task"], r["seed"]) for r in group]
        return {
            "expected": len(group), "matched": len(matched), "transitions": dict(sorted(transitions.items())),
            "baseline": summarize([before_rows[key] for key in keys]),
            "candidate": summarize([after_rows[key] for key in keys]),
            **{field: mean_field(matched, field) for field in
               ("precision_delta_both_success", "steps_delta_both_success", "steps_delta_both_rolled")},
        }

    return {
        "protocol": "modular-coverage-comparison-v1",
        "baseline_fingerprint": before["controller"]["fingerprint_sha256"],
        "candidate_fingerprint": after["controller"]["fingerprint_sha256"],
        "summary": comparison_summary(pairs),
        "per_task": {task: comparison_summary([r for r in pairs if r["task"] == task])
                     for task in after["case_config"]["tasks"]},
        "pairs": pairs,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--subset", action="store_true", help="Allow a deliberate candidate subset")
    cli.add_argument("--out", type=Path, required=True)
    options = cli.parse_args()
    report = compare(options.baseline, options.candidate, options.subset)
    with options.out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    summary = report["summary"]
    print(json.dumps(summary))
    return int(summary["matched"] != summary["expected"])


if __name__ == "__main__":
    raise SystemExit(main())
