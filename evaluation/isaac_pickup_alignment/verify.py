"""Check transfer provenance, role coverage, renderer execution and per-view parity."""

import argparse
import hashlib
import json
from pathlib import Path

from .score import DOMAINS, ROLES


def verify(evidence):
    def read(name):
        return json.loads((evidence / name).read_text())

    m = read("source-manifest.json")
    gpu = read("modal-run.json")
    physics = read("physics.json")
    rows = read("champion.json")["rows"]
    seeds = list(range(98175000, 98175004))
    if (
        m["split"] != "transfer_only"
        or m["seeds"] != seeds
        or [r["seed"] for r in physics] != seeds
    ):
        raise ValueError("Unexpected transfer parents")
    if (
        gpu["manifest_sha256"]
        != hashlib.sha256((evidence / "source-manifest.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Staged USD manifest differs from GPU run")
    captures = [e for e in gpu["events"] if e["event"] == "capture"]
    if gpu["exit_code"] or {f"{c['lighting']}_{c['table']}" for c in captures} != set(
        DOMAINS[1:]
    ):
        raise ValueError("Incomplete Isaac render")
    if any(c["views"] != 24 for c in captures):
        raise ValueError("Missing camera products")
    expected = {(s, d) for s in seeds for d in (*DOMAINS, "native_brass")}
    if (
        len(rows) != len(expected)
        or {(r["seed"], r["domain"]) for r in rows} != expected
    ):
        raise ValueError("Missing or duplicate predictions")
    for row in physics:
        for count in row["usd"].values():
            if count["RigidBodyAPI"] or count["joints"] or count["ArticulationRootAPI"]:
                raise ValueError("Reassess dynamics scope for changed export")
    native_hashes = {p["seed"]: p["native_rgb_packet_sha256"] for p in physics}
    for r in rows:
        if (
            r["domain"] == "native"
            and r["rgb_packet_sha256"] != native_hashes[r["seed"]]
        ):
            raise ValueError(
                "Offline native packet differs from participant engine wire bytes"
            )
        if set(r["views"]) != {
            f"{p}/{role}" for p in ("current", "goal") for role in ROLES
        }:
            raise ValueError("Missing coverage")
        if r["domain"] in DOMAINS[1:]:
            for view in r["views"].values():
                iou = view["native_iou"]
                if iou is not None and iou < 0.95:
                    raise ValueError(
                        f"Target silhouette parity failed: {r['seed']} {iou}"
                    )
        if (r["object"] == "bolt") != ("act" in r):
            raise ValueError("Incompatible ACT routing")
    print(
        f"{len(seeds)} transfer parents; {len(captures)} RTX captures; {len(rows)} predictions verified"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    verify(p.parse_args().evidence)
