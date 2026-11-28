"""Require matched raw JPEG resets and reconstruct contact endpoints from substep traces."""

import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

from .physical import panel

ARMS = ("geometric", "original", "control", "corrected")


def summarize(root):
    records = []
    for case in panel()["cases"]:
        matches = []
        for arm in ARMS:
            policy = "champion" if arm == "geometric" else "act"
            prefix = root / arm / f"{case['seed']}-{policy}"
            r = json.loads(prefix.with_suffix(".json").read_bytes())
            matches.append((r["case"], r["initial_hash"], r["reset_camera_sha256"]))
            if r["case"] != {**case, "task": "bolt_to_tray", "dx_m": 0.0}:
                raise ValueError("Unexpected evaluation layout")
            compressed = prefix.with_suffix(".json.gz").read_bytes()
            if hashlib.sha256(compressed).hexdigest() != r["trace_sha256"]:
                raise ValueError("Trace digest mismatch")
            trace = json.loads(gzip.decompress(compressed))
            rows = trace["rows"]
            if [row[0] for row in rows] != list(range(1, r["steps"] + 1)):
                raise ValueError("Missing substep")
            for event, pads, height in (
                ("pad", 1, None),
                ("two_pad", 2, None),
                ("two_pad_lift_10mm", 2, 0.010),
                ("two_pad_lift_55mm", 2, 0.055),
            ):
                first = next(
                    (
                        row[0]
                        for row in rows
                        if row[2] >= pads and (height is None or row[3] >= height)
                    ),
                    None,
                )
                if first != r["events"][event]:
                    raise ValueError(f"Contact endpoint differs for {event}")
            if arm != "geometric" and (
                r["max_controller_target_error_rad"] > 1e-8 or r["policy_seconds"] > 90
            ):
                raise ValueError("Invalid execution or time budget")
            records.append({**r, "arm": arm})
        if not all(x == matches[0] for x in matches):
            raise ValueError("Unpaired reset state or JPEGs")
    summary = {}
    for split in ("control", "eval"):
        summary[split] = {}
        for arm in ARMS:
            trials = [
                r for r in records if r["arm"] == arm and r["case"]["split"] == split
            ]
            summary[split][arm] = {
                "n": len(trials),
                "success": sum(r["success"] for r in trials),
                "stops": sum(bool(r["stop"]) for r in trials),
                **{
                    k: sum(r["events"][k] is not None for r in trials)
                    for k in (
                        "pad",
                        "two_pad",
                        "two_pad_lift_10mm",
                        "two_pad_lift_55mm",
                        "handoff",
                        "rest_placement",
                    )
                },
                "mean_score": statistics.mean(r["score"] for r in trials),
                "max_act_s": max(r["policy_seconds"] for r in trials),
                "max_startup_s": max(r["startup_seconds"] for r in trials),
            }
    return {"summary": summary, "trials": records}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = summarize(a.raw)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
