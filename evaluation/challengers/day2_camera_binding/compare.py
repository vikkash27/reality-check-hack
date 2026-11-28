"""Validate paired inputs and count settled placements independently of mismatch holds."""
import argparse
import json
from pathlib import Path


POSITIVE = {"near", "far"}
CONTRADICTIONS = {"swap-text", "swap-goal", "wrong-seat"}


def index(reports):
    rows = {}
    for file in reports:
        report = json.loads(file.read_text())
        for row in report["cases"]:
            key = (row["seed"], row["case"])
            if key in rows:
                raise ValueError(f"Duplicate case {key}")
            rows[key] = row
    return rows


def compare(baseline, candidate):
    if set(baseline) != set(candidate):
        raise ValueError("Different case banks")
    positive, contradictions, controls = [], [], []
    for key, a in sorted(baseline.items()):
        b = candidate[key]
        for field in ("reset", "goal_sha256", "instruction", "goals", "source_distance_to_tray_m"):
            if a[field] != b[field]:
                raise ValueError(f"{key} mismatched {field}")
        for row in (a, b):
            if row["success"] and not all(p["met"] and p["released"] and p["at_rest"] for p in row["final"]):
                raise ValueError(f"{key} completed without a settled placement")
        seed, case = key
        if case in POSITIVE | CONTRADICTIONS and a["reset"] != baseline[seed, "near"]["reset"]:
            raise ValueError(f"{key} changed the sibling reset")
        if case == "swap-text":
            if (a["goal_sha256"], a["instruction"]) != (
                baseline[seed, "near"]["goal_sha256"], baseline[seed, "far"]["instruction"]
            ):
                raise ValueError(f"{key} failed to isolate language")
        if case == "swap-goal":
            if (a["goal_sha256"], a["instruction"]) != (
                baseline[seed, "far"]["goal_sha256"], baseline[seed, "near"]["instruction"]
            ):
                raise ValueError(f"{key} failed to isolate the goal images")
        if case == "wrong-seat" and (a["goal_sha256"] == baseline[seed, "near"]["goal_sha256"]
                                     or a["instruction"] != baseline[seed, "near"]["instruction"]):
            raise ValueError(f"{key} failed to isolate the destination image")
        if case == "far" and a["goal_sha256"] == baseline[seed, "near"]["goal_sha256"]:
            raise ValueError(f"{key} has no source contrast")
        if case in POSITIVE:
            positive.append((key, a, b))
        elif case in CONTRADICTIONS:
            contradictions.append((key, a, b))
        else:
            controls.append((key, a, b))

    def safety(rows):
        return {
            "protective_stops": sum(r["stops"] is not None for r in rows),
            "scorer_violations": sum(bool(r["violations"]) for r in rows),
            "decoy_moves": sum(bool(r["decoy_moves"]) for r in rows),
            "clamp_steps": sum(sum(r["clamps"].values()) for r in rows),
            "max_native_act_s": max(r["native_act_s"] for r in rows),
            "max_native_p95_ms": max(r["native_p95_ms"] for r in rows),
        }

    return dict(
        pairs=len(baseline), valid_pairs=len(positive), contradiction_pairs=len(contradictions),
        champion_completions=sum(a["success"] for _, a, _ in positive),
        challenger_completions=sum(b["success"] for _, _, b in positive),
        gains=[key for key, a, b in positive if b["success"] and not a["success"]],
        regressions=[key for key, a, b in positive if a["success"] and not b["success"]],
        champion_contradiction_contacts=[key for key, a, _ in contradictions if a["first_contact"]],
        challenger_contradiction_contacts=[key for key, _, b in contradictions if b["first_contact"]],
        controls=[dict(case=key[1], success=[a["success"], b["success"]], score=[a["score"], b["score"]],
                       identical_applied=a["applied_sha256"] == b["applied_sha256"]) for key, a, b in controls],
        champion_safety=safety(baseline.values()), challenger_safety=safety(candidate.values()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--champion", type=Path, nargs="+", required=True)
    cli.add_argument("--challenger", type=Path, nargs="+", required=True)
    args = cli.parse_args()
    print(json.dumps(compare(index(args.champion), index(args.challenger)), indent=2))
