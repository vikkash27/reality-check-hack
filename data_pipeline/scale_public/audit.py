"""Reconcile the exact unique-reset release, its loader receipts and excluded public panels."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

from .load import index
from .protocol import FAMILIES, QUOTAS, STOCK, case


def at(rev, path):
    return json.loads(subprocess.check_output(["git", "show", rev + ":" + path]))


def exclusions(shared):
    # The pilot protocol reserves all 32 promotion parents here without rendering them.
    from sys import modules

    from .protocol import stock

    stock()
    protocol = modules["scale_stock.protocol"]
    frozen = [
        e for name in ("train", "validation", "sealed") for e in protocol.cases(name)
    ]
    seeds = {r["seed"] for r in frozen}
    sealed = {r["seed"] for r in frozen if r["split"] == "sealed"}
    hashes = set()
    for pf in (shared / "public-curriculum/stock-v1/episodes").glob("*/episode.json"):
        ep = json.loads(pf.read_text())
        if ep.get("initial_hash"):
            hashes.add(ep["initial_hash"])
    nut = at("e1d220f", "data_pipeline/nut_teacher/evidence/panel.json")
    seeds.update(nut["excluded_seed_ids"])
    seeds.update(ep["seed"] for ep in nut["cases"])
    hashes.update(nut["excluded_reset_hashes"])
    bank = json.loads(
        (shared / "nut-teacher/dex11-rgb-v1/windows/manifest.json").read_text()
    )
    hashes.update(e["initial"]["physics"] for e in bank["source"]["episodes"].values())
    washer = at("7ac3927", "training/public_washer_correction/protocol.json")
    for name in (
        "pilot_train",
        "fresh_train",
        "washer_test",
        "bolt_test",
        "fixture_test",
        "curriculum_train",
    ):
        seeds.update(washer[name])
    seeds.update([8172400, 8172401, 8172410, 8172411])
    return seeds, hashes, sealed


def coverage(rows):
    positive = [r for r in rows if r["admitted"]]
    failures = [r for r in rows if not r["admitted"]]

    def group(fn, subset):
        return dict(sorted(Counter(v for r in subset for v in fn(r)).items()))

    def pose_counts(subset):
        return group(
            lambda r: [
                v["asset"] + "/" + v["posture"]
                for v in r.get("scene", {}).get("parts", {}).values()
            ],
            subset,
        )

    def clutter(r):
        if "clutter_assets" in r:
            return r["clutter_assets"].values()
        # Fixed stock task spec maps each clutter slot to its actual part asset.
        slots = (
            ("washer_m12", "washer_m16", "washer_m20")
            if r["family"] == "fixture"
            else ("nut_m12", "nut_m16", "nut_m20", "nut_m24")
        )
        return [
            slots[int(n.removeprefix("clutter"))]
            for n in r.get("scene", {}).get("clutter", [])
        ]

    return {
        "attempts": len(rows),
        "successes": len(positive),
        "failures": len(failures),
        "mean_success_score": mean(r["score"] for r in positive) if positive else None,
        "rooms_success": group(lambda r: [r["room"]], positive),
        "rooms_attempted": group(lambda r: [r["room"]], rows),
        "posture_attempts": pose_counts(rows),
        "posture_successes": pose_counts(positive),
        "hard_attempts": group(
            lambda r: [r["requested_stress"]] if "requested_stress" in r else [], rows
        ),
        "hard_successes": group(
            lambda r: [r["requested_stress"]] if "requested_stress" in r else [],
            positive,
        ),
        "instructions": group(
            lambda r: [r["instruction"]] if "instruction" in r else [], positive
        ),
        "clutter_attempts": group(clutter, rows),
        "clutter_successes": group(clutter, positive),
        "teacher_revisions": group(
            lambda r: [r.get("teacher", "layout_rejected")], rows
        ),
        "translated_attempts": sum(bool(r["dx_m"]) for r in rows),
        "terminal_decoy_violations": group(
            lambda r: r.get("decoy_violations", []), rows
        ),
        "decoys_unclear": sum(r.get("decoys_clear") is False for r in rows),
        "protective_stops": group(
            lambda r: [str(r["protective_stop"])] if r.get("protective_stop") else [],
            rows,
        ),
        "failure_reasons": group(lambda r: [str(r["rejection"])], failures),
        "successful_with_retry": sum(
            any(c["phase"].split("/")[-1] == "retry" for c in r["calls"])
            for r in positive
        ),
        "elapsed_worker_seconds": sum(r["seconds"] for r in rows),
    }


def audit(root, final):
    doc = index(str(root / "index.json"))
    eps = [e for sh in doc["shards"] for e in sh["episodes"]]
    rows = [json.loads(p.read_text()) for p in (root / "ledger").glob("*.json")]
    seeds = {r["seed"] for r in rows}
    if len(seeds) != len(rows):
        raise ValueError("Duplicate ledger seed")
    for r in rows:
        if any(
            r[k] != v for k, v in case(r["family"], r["ordinal"], r["split"]).items()
        ):
            raise ValueError("Case differs from frozen plan")
    approved = {r["seed"]: r for r in rows if r["admitted"]}
    for ep in eps:
        if any(approved[ep["seed"]][k] != v for k, v in ep.items()):
            raise ValueError("Shard/ledger membership mismatch")
    prev, old_hashes, sealed = exclusions(root.parents[1])
    current_hashes = {r["initial_hash"] for r in rows if "initial_hash" in r}
    if seeds & prev or current_hashes & old_hashes or len(sealed) != 32:
        raise ValueError("Cross-panel overlap")
    read_seeds = set()
    sample_count = 0
    for sh in doc["shards"]:
        receipt = root / "readback" / (sh["sha256"] + ".json")
        if receipt.exists():
            result = json.loads(receipt.read_text())
            read_seeds.update(map(int, result))
            sample_count += sum(result.values())
    by_split = {
        s: {
            f: coverage([r for r in rows if r["split"] == s and r["family"] == f])
            for f in FAMILIES
        }
        for s in ("train", "validation")
    }
    if final and (
        doc["train_counts"] != QUOTAS or set(approved) != read_seeds or len(eps) != 1012
    ):
        raise ValueError(
            "Final quotas, membership or remote loader receipts incomplete"
        )
    return {
        "index_sha256": hashlib.sha256((root / "index.json").read_bytes()).hexdigest(),
        "stock_revision": STOCK,
        "training": doc["train_counts"],
        "published_episodes": len(eps),
        "distinct_published_initial_hashes": len({ep["initial_hash"] for ep in eps}),
        "shards": len(doc["shards"]),
        "bytes": sum(s["bytes"] for s in doc["shards"]),
        "ledger_attempts": len(rows),
        "exclusions": {
            "prior_seed_ids": len(prev),
            "prior_known_reset_hashes": len(old_hashes),
            "sealed_seed_ids": len(sealed),
            "overlapping_seed_ids": 0,
            "overlapping_known_reset_hashes": 0,
        },
        "loader_readback_episodes": len(read_seeds),
        "loader_readback_windows": sample_count,
        "by_split": by_split,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--final", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(
        json.dumps(audit(a.root, a.final), sort_keys=True, indent=2) + "\n"
    )
