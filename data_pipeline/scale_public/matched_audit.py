"""Verify that disturbed/alternative branches share the exact action and observation history at choice."""

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .load import get


def audit(root):
    manifests = {
        p.stem: json.loads(p.read_text()) for p in (root / "matched").glob("*.json")
    }
    arms = defaultdict(dict)
    commands = {}
    frame_hashes = {}
    idx = json.loads((root / "critique-index.json").read_text())
    for shard in idx["shards"]:
        if not manifests.keys() & set(shard["keys"]):
            continue
        with get(shard["path"], shard["sha256"]) as blob, tarfile.open(blob) as outer:
            for member in outer:
                key = Path(member.name).stem
                if key not in manifests:
                    continue
                m = manifests[key]
                with tarfile.open(fileobj=outer.extractfile(member)) as inner:
                    header = json.load(inner.extractfile("events.json"))
                    if (
                        header["trajectory_sha256"] != m["trajectory_sha256"]
                        or not m["replayed"]
                    ):
                        raise ValueError("Matched episode journal mismatch")
                    with np.load(
                        io.BytesIO(inner.extractfile("commands.npz").read()),
                        allow_pickle=False,
                    ) as labels:
                        commands[key] = labels["action"]
                        # Public state comparison is required at the decision as well as action prefix.
                        frame_hashes[key] = {
                            int(t): hashlib.sha256(
                                labels["state"][i].tobytes()
                                + b"".join(
                                    inner.extractfile(f"{t}-{r}.jpg").read()
                                    for r in ("wrist", "left", "right")
                                )
                            ).hexdigest()
                            for i, t in enumerate(labels["frames"])
                        }
                    arms[m["seed"]][m["intervention"]["arm"]] = key
    outcomes = []
    for seed, group in sorted(arms.items()):
        clean = manifests[group["clean"]]
        disturbed = manifests[group["disturbed"]]
        if any(
            manifests[key]["initial_hash"] != clean["initial_hash"]
            for key in group.values()
        ):
            raise ValueError("Unmatched start")
        info = disturbed["intervention"]
        item = {
            "seed": seed,
            "family": clean["family"],
            "condition": info["condition"],
            "clean": clean["success"],
            "disturbed": disturbed["success"],
            "changed_ticks": len(info["affected_ticks"]),
            "covered_frames": len(info["covered_frames"]),
            "initial_hash": clean["initial_hash"],
            "edge_distance_m": disturbed.get("terminal_center_to_nearest_inner_edge_m"),
        }
        if "alternate" in group:
            alt = manifests[group["alternate"]]
            choice = alt["intervention"]["override"]
            item.update(alternate=alt["success"], choice=choice)
            if choice:
                t = choice["step"]
                a, b = group["disturbed"], group["alternate"]
                if (
                    commands[a][:t].tobytes() != commands[b][:t].tobytes()
                    or t not in frame_hashes[a]
                    or frame_hashes[a][t] != frame_hashes[b].get(t)
                ):
                    raise ValueError(f"Divergence before branch at {seed}:{t}")
                item["matched_prefix_sha256"] = hashlib.sha256(
                    commands[a][:t].tobytes()
                ).hexdigest()
                item["matched_public_state_rgb_sha256"] = frame_hashes[a][t]
        outcomes.append(item)
    if len(outcomes) != 36 or len(commands) != 84:
        raise ValueError(
            f"Matched panel incomplete ({len(outcomes)} parents, {len(commands)} arms)"
        )
    return {
        "parents": len(outcomes),
        "arms": len(commands),
        "family_counts": dict(Counter(r["family"] for r in outcomes)),
        "outcomes": outcomes,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    (a.root / "matched-audit.json").write_text(
        json.dumps(audit(a.root), indent=2, sort_keys=True) + "\n"
    )
