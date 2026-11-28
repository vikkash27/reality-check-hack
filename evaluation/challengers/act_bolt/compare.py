"""Fail closed on missing, mismatched or corrupted paired trials."""

import argparse
import gzip
import hashlib
import json
import statistics
import struct
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_case(folder, seed, room, arm):
    file = folder / f"{seed}-{arm}.json"
    report = json.loads(file.read_bytes())
    if (
        report["case"]
        != {"seed": seed, "room": room, "task": "bolt_to_tray", "dx_m": 0}
        or report["arm"] != arm
    ):
        raise ValueError(f"Case mismatch in {file}")
    trace = file.with_suffix(".json.gz").read_bytes()
    if hashlib.sha256(trace).hexdigest() != report["trace_sha256"]:
        raise ValueError(f"Trace digest mismatch in {file}")
    trace = json.loads(gzip.decompress(trace))
    rows = trace["rows"]
    if [r[0] for r in rows] != list(range(1, report["steps"] + 1)):
        raise ValueError(f"Trace steps are incomplete in {file}")
    applied = hashlib.sha256(
        b"".join(struct.pack("<7d", *r[1]) for r in rows)
    ).hexdigest()
    if applied != report["applied_sha256"]:
        raise ValueError(f"Applied-row digest mismatch in {file}")
    if (
        len(trace["calls"]) != report["call_count"]
        or abs(sum(c["seconds"] for c in trace["calls"]) - report["policy_seconds"])
        > 1e-8
    ):
        raise ValueError(f"Call timing mismatch in {file}")
    return report


def summarize(rows):
    return {
        "cases": len(rows),
        "complete": sum(r["success"] for r in rows),
        "mean_score": statistics.mean(r["score"] for r in rows),
        "stops": sum(bool(r["stop"]) for r in rows),
        "stop_limits": dict(Counter(r["stop"]["limit"] for r in rows if r["stop"])),
        "first_events": {
            k: sum(r["events"][k] is not None for r in rows) for k in rows[0]["events"]
        },
        "max_policy_seconds": max(r["policy_seconds"] for r in rows),
        "median_policy_seconds": statistics.median(r["policy_seconds"] for r in rows),
        "over_local_60s": sum(r["policy_seconds"] > 60 for r in rows),
        "by_posture": {
            k: {
                "n": sum(r["posture"] == k for r in rows),
                "complete": sum(r["posture"] == k and r["success"] for r in rows),
            }
            for k in sorted({r["posture"] for r in rows})
        },
    }


def compare(champion, act):
    cases = json.loads((HERE / "panel.json").read_bytes())["cases"]
    rows = {"champion": [], "act": []}
    pairs = Counter()
    for case in cases:
        a = read_case(champion, **case, arm="champion")
        b = read_case(act, **case, arm="act")
        for k in ("initial_hash", "reset_camera_sha256", "case", "posture"):
            if a[k] != b[k]:
                raise ValueError(f"Unpaired {k} for {case['seed']}")
        if b["max_controller_target_error_rad"] > 1e-8:
            raise ValueError(f"Target drift for {case['seed']}")
        for r in (a, b):
            rows[r["arm"]].append(r)
        pairs[
            {
                (True, True): "both",
                (True, False): "champion_only",
                (False, True): "act_only",
                (False, False): "neither",
            }[a["success"], b["success"]]
        ] += 1
    return {
        "arms": {arm: summarize(group) for arm, group in rows.items()},
        "paired_completions": dict(pairs),
        "matched_reset_and_all_six_jpegs": len(cases),
        "applied_trace_hashes_verified": 2 * len(cases),
        "max_reconstructed_command_error_rad": max(
            r["max_controller_target_error_rad"] for r in rows["act"]
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("champion", type=Path)
    p.add_argument("act", type=Path)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))
