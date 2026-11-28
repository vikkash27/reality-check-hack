"""Publish checksums for the data, the complete attempt ledger and the decision evidence."""

import argparse
import json
import subprocess
import tarfile
from pathlib import Path

import modal

from .publish import PREFIX, VOLUME, digest, dump, upload


def summary(root):
    jobs = []
    for path in sorted((root / "cloud").glob("*/*.ready.json")):
        r = json.loads(path.read_text())["receipt"]
        jobs.append(r)
    regular = [r for r in jobs if not r.get("recovered_before_repacking")]
    return {
        "apps": [
            json.loads(p.read_text())
            for p in sorted((root / "cloud").glob("*/app.json"))
        ],
        "returned_inputs": len(jobs),
        "cpu_process_seconds": sum(
            r["cpu_seconds"] for r in regular if r.get("cpu_seconds") is not None
        ),
        "metered_worker_wall_seconds": sum(r["seconds"] for r in regular),
        "salvaged_attempts": sum(
            len(r["attempts"]) for r in jobs if r.get("recovered_before_repacking")
        ),
        "successes": sum(m["admitted"] for r in jobs for m in r["attempts"]),
        "attempts": sum(len(r["attempts"]) for r in jobs),
    }


def release(root):
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    audit = json.loads((root / "final-audit.json").read_text())
    matched = json.loads((root / "matched-audit.json").read_text())
    if (
        audit["published_episodes"] != 1012
        or audit["loader_readback_episodes"] != 1012
        or matched["parents"] != 36
    ):
        raise ValueError("Final acceptance evidence incomplete")
    critique = json.loads((root / "critique-index.json").read_text())
    retained = {key for s in critique["shards"] for key in s["keys"]}
    rows = [json.loads(p.read_text()) for p in sorted((root / "ledger").glob("*.json"))]
    expected = {str(r["seed"]) for r in rows if r["steps"]}
    missing = sorted(expected - retained)
    evidence = root / "staging" / "attempt-evidence.tar.gz"
    with tarfile.open(evidence, "w:gz", compresslevel=3) as tar:
        for directory in ("ledger", "matched", "readback", "milestones"):
            tar.add(root / directory, arcname=directory)
        for p in sorted((root / "cloud").glob("*/*.json")):
            tar.add(p, arcname=str(p.relative_to(root)))
        for file in (
            "final-audit.json",
            "matched-audit.json",
            "critique-index.json",
            "index.json",
            "scratch-watermark.json",
            "soak.log",
        ):
            tar.add(root / file, arcname=file)
    evidence_sha = digest(evidence)
    evidence_path = f"{PREFIX}/evidence/{evidence_sha}.tar.gz"
    upload(volume, evidence, evidence_path)
    first = min(
        p.stat().st_birthtime - json.loads(p.read_text())["seconds"]
        for p in (root / "ledger").glob("*.json")
        if p.name
    )
    final = (root / "milestones/1000.json").stat().st_mtime
    seconds = final - first
    result = {
        "task": "DEX-11",
        "base": "fefde3cae2ed7e55d79a4330ce9ec154c37409ea",
        "stock_collector": audit["stock_revision"],
        "competition_pack": "60b22acaa2deda6b93b18d8af04e178f62a7c561",
        "code": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "volume": VOLUME,
        "environment": "main",
        "archive": {
            "path": evidence_path,
            "sha256": evidence_sha,
            "bytes": evidence.stat().st_size,
        },
        "training_release": json.loads((root / "milestones/1000.json").read_text()),
        "loader_readback_windows": audit["loader_readback_windows"],
        "critique": {
            "sha256": digest(root / "critique-index.json"),
            "entries": len(retained),
            "journal_missing_for_physical_attempts": missing,
        },
        "decision_matched": {
            "parents": matched["parents"],
            "arms": matched["arms"],
            "verified_choice_points": sum(
                "matched_prefix_sha256" in m for m in matched["outcomes"]
            ),
        },
        "elapsed_seconds": seconds,
        "training_successes_per_hour": 3600000 / seconds,
        "cloud": summary(root),
    }
    out = root / "release.json"
    dump(out, result)
    sha = digest(out)
    remote = f"{PREFIX}/releases/{sha}.json"
    upload(volume, out, remote)
    print(json.dumps({"path": remote, "sha256": sha, "release": result}, indent=2))
    evidence.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    release(p.parse_args().root)
