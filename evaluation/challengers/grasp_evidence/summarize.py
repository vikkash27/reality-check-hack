"""Verify reset pairing and attribute contact/lift to the controller that acted."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


def summarize(folder):
    episodes = []
    resets = defaultdict(set)
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text())
        if "trace_sha256" not in row:
            continue
        trace = path.with_suffix(".jsonl.gz")
        if hashlib.sha256(trace.read_bytes()).hexdigest() != row["trace_sha256"]:
            raise ValueError(f"Trace mismatch: {trace}")
        with gzip.open(trace, "rt") as stream:
            steps = [json.loads(line) for line in stream]
        if [s["step"] for s in steps] != list(range(row["steps"])):
            raise ValueError(f"Nonconsecutive trace: {trace}")
        row["contact_by_source"] = {}
        for source, count in row["commanded_source_steps"].items():
            owned = [s for s in steps if s["source"] == source]
            if len(owned) != count:
                raise ValueError(f"Source accounting mismatch: {trace}")
            contact = [s for s in owned if s["contacts"]]
            row["contact_by_source"][source] = {
                "steps": len(contact),
                "peak_contact_lift_mm": round(1000*max([0.] + [s["lift_m"] for s in contact]), 2),
            }
        resets[row["seed"]].add((row["reset"], row["rgb"]))
        row["split"] = "holdout" if row["seed"] in PROTOCOL["holdout"] else "diagnostic"
        episodes.append(row)
    if not episodes or any(len(hashes) != 1 for hashes in resets.values()):
        raise ValueError("Missing results or unpaired physics/RGB at reset")
    return episodes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.folder), indent=2) + "\n")
