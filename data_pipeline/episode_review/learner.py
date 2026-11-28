"""Materialise only reviewed, replay-matched imitation windows for transfer_fit_data.read."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from .store import digest, locked, read, reconcile, write


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local(root, name):
    root = root.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source artifact escaped the declared shard")
    return path


def materialise(store, output):
    """Build an immutable union of the latest receipt in every registered batch."""
    episodes, queue, indexes = {}, [], {}
    decisions = defaultdict(set)
    rows_by_key = {}
    review_history = defaultdict(list)
    with locked(store):
        for receipt_path in sorted(store.glob("batches/*/receipt.json")):
            receipt = read(receipt_path)
            base = receipt_path.parent
            manifest = read(base / "manifest.json")
            rev = base / "reviews" / receipt["review_revision"]
            review = read(rev / "review.json")
            feedback = reconcile(manifest, review)
            if (
                base.name != digest(manifest)
                or digest(review) != rev.name
                or digest(feedback) != receipt["round_trip"]["feedback_sha256"]
                or read(rev / "feedback.json") != feedback
            ):
                raise ValueError("Review-store integrity mismatch")
            by_id = {row["episode_hash"]: row for row in manifest["episodes"]}
            for decision in feedback:
                key = (decision["episode_hash"], decision["action_hash"])
                decisions[key].add(decision["gate"])
                review_history[key].append(
                    {
                        "batch_id": base.name,
                        "revision": rev.name,
                        "reviewer": decision["review"]["reviewer"],
                        "origin": decision["review_origin"],
                        "gate": decision["gate"],
                    }
                )
                rows_by_key[key] = (by_id[key[0]], manifest["sources"], decision)

    windows = []
    unique_windows = {}
    duplicate_windows = 0
    withheld = 0
    for key, gates in sorted(decisions.items()):
        row, sources, decision = rows_by_key[key]
        # A hold or exclusion in any batch vetoes fitting this identity.
        if "excluded" in gates:
            withheld += 1
            continue
        if gates != {"imitation"}:
            queue.append(
                {
                    "episode_hash": key[0],
                    "action_hash": key[1],
                    "gates": sorted(gates),
                    "family": row["family"],
                    "stage": row["stage"],
                    "split": row["split"],
                    "fit_critic": gates == {"critic_recovery"}
                    and row["split"] == "train",
                    "review_history": review_history[key],
                    "source_role": row.get("source_role"),
                    "source_privilege": row.get("source_privilege"),
                    "source": sources,
                    "locator": row.get("source", row.get("source_pointer")),
                    "reasons": decision["reasons"],
                }
            )
            continue
        src = row["source"]
        shard = local(Path(sources["native_root"]), src["shard"])
        if shard not in indexes:
            path = local(shard, src["manifest"])
            indexes[shard] = (file_digest(path), read(path))
        source_hash, index = indexes[shard]
        if source_hash != src["manifest_sha256"]:
            raise ValueError("Producer manifest changed after review")
        parent = row["parent"]
        episodes[key[0]] = dict(
            index["source"]["episodes"][parent],
            review_parent=parent,
            action_sha256=key[1],
            source_role=row.get("source_role"),
            source_privilege=row.get("source_privilege"),
            policy=row.get("source_policy"),
            review_history=review_history[key],
        )
        approved = {w["file"]: w["sha256"] for w in src["windows"]}
        matched = set()
        for w in index["windows"]:
            if w["parent"] != parent or w["file"] not in approved:
                continue
            if (
                w["file"] in matched
                or approved[w["file"]] != w["sha256"]
                or w["split"] != "train"
            ):
                raise ValueError("Review window differs from producer index")
            matched.add(w["file"])
            sample_key = (w["instruction"], w["sha256"])
            if sample_key in unique_windows:
                unique_windows[sample_key]["also_recorded_at"].append(
                    {"episode": key[0], "frame": w["frame"]}
                )
                duplicate_windows += 1
                continue
            sample = dict(
                w,
                file=f"{key[0]}-{w['frame']:04}.npz",
                parent=key[0],
                also_recorded_at=[],
            )
            unique_windows[sample_key] = sample
            windows.append(
                (
                    local(shard, w["file"]),
                    sample,
                )
            )
        if not approved or matched != set(approved):
            raise ValueError("Missing approved learner windows")

    manifest = {
        "source": {"episodes": episodes, "family": "reviewed_native_practice"},
        "windows": [w for _, w in windows],
    }
    revision = digest({"manifest": manifest, "queue": queue})
    dest = output / revision
    with locked(output):
        dest.mkdir(exist_ok=True)
        for path, w in windows:
            target = dest / w["file"]
            if not target.exists():
                with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
                    tmp = Path(f.name)
                try:
                    shutil.copyfile(path, tmp)
                    if file_digest(tmp) != w["sha256"]:
                        raise ValueError("Window checksum mismatch at export")
                    tmp.replace(target)
                finally:
                    tmp.unlink(missing_ok=True)
            elif file_digest(target) != w["sha256"]:
                raise ValueError("Published window changed")
        write(dest / "recovery-review.json", queue)
        write(dest / "manifest.json", manifest)
    return {
        "dataset": str(dest),
        "windows": len(windows),
        "duplicate_windows_removed": duplicate_windows,
        "imitation_episodes": len(episodes),
        "review_or_recovery_episodes": len(queue),
        "excluded_episodes": withheld,
        "unique_episode_actions": len(decisions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(materialise(args.store.resolve(), args.out.resolve()), indent=2))
