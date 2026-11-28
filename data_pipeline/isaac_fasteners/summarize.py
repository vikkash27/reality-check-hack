"""Join verified renderer receipts, paired native scores and exact workspace meter records."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path

SHARDS = ("pilot", "coverage-a", "coverage-b", "coverage-c", "coverage-d")
VOLUME = "reality-check-flux3-pilot"
PREFIX = "/isaac-fasteners/20261128T2227/perception"


def read(path):
    return json.loads(path.read_text())


def archive_identity(path):
    with path.open("rb") as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, "sha256").hexdigest())


def native_pairs(work, shard):
    baseline, candidate = [read(work / f"native-{shard}-{arm}.json") for arm in ("baseline", "candidate")]
    shared = ("calibration_digest", "runtime", "bundle_published_from")
    if any(baseline[key] != candidate[key] for key in shared):
        raise ValueError(f"Mismatched native runtime or calibration: {shard}")
    rows = []
    for old, new in zip(baseline["native"], candidate["native"], strict=True):
        fields = ("seed", "room", "size", "initial_state", "initial_images", "instruction")
        if any(old[key] != new[key] for key in fields):
            raise ValueError(f"Unpaired native reset {shard}: {old['seed']}")
        score_fields = ("score", "success", "steps", "stop", "reason", "first_contact", "clamps",
                        "applied_sha256", "decoys_clear")
        rows.append(dict(
            **{key: old[key] for key in fields},
            candidate={key: new[key] for key in score_fields},
            baseline={key: old[key] for key in score_fields},
            equal_applied_actions=new["applied_sha256"] == old["applied_sha256"],
        ))
    return rows


def summarize(work, billing):
    bank, cases, scans = {}, [], []
    ids, parents, states = set(), set(), set()
    for shard in SHARDS:
        cases.extend(native_pairs(work, shard))
        folder = work / f"verified-{shard}-v1"
        if not (folder / "validation.json").is_file():
            continue
        validation = read(folder / "validation.json")
        index = read(folder / "native.json")["rows"]
        shard_parents, shard_states = {row["parent"] for row in index}, {row["state"] for row in index}
        if (parents & shard_parents or states & shard_states or len(shard_parents) != len(index)
                or len(shard_states) != len(index)):
            raise ValueError("Parent or native physics state crosses shards")
        parents.update(shard_parents)
        states.update(shard_states)
        remote = work / f"render-{shard}-v1"
        receipt = read(remote / "result.json")
        ids.add(receipt["app_id"])
        usage_path = remote / "usage.json"
        archive = work / "delivery" / f"{shard}.tar.gz"
        bank[shard] = dict(validation=validation, modal=receipt,
                           usage=read(usage_path) if usage_path.is_file() else None,
                           archive=dict(volume=VOLUME, path=f"{PREFIX}/{archive.name}", **archive_identity(archive)))
        static = work / f"static-{shard}-candidate.json"
        if static.is_file():
            scans.extend(read(static)["static_grounding"])
    if len({row["seed"] for row in cases}) != len(cases):
        raise ValueError("Duplicate native evaluation seeds")
    attempts = {}
    for path in sorted(work.glob("render-*/result.json")):
        receipt = read(path)
        if receipt["app_id"] in ids:
            continue
        ids.add(receipt["app_id"])
        attempts[path.parent.name] = receipt
    contact_ids = {
        receipt["app_id"] for path in (work / "contacts-v1").glob("*/run.json")
        if "app_id" in (receipt := read(path))
    }
    cost_rows = read(billing)
    costs = [row for row in cost_rows if row["object_id"] in ids]
    contact_costs = [row for row in cost_rows if row["object_id"] in contact_ids]
    totals = {key: sum(row["validation"][key] for row in bank.values())
              for key in ("parents", "paired_observations", "rgb_files", "mask_files")}
    splits, coverage, visibility = Counter(), Counter(), Counter()
    for row in bank.values():
        data = row["validation"]
        splits.update(data["split_counts"])
        coverage.update(data["coverage"])
        visibility.update(data["target_visibility"])
    render_cost = sum(Decimal(row["cost"]) for row in costs)
    contact_cost = sum(Decimal(row["cost"]) for row in contact_costs)
    totals.update(splits=dict(splits), coverage=dict(coverage), visibility=dict(visibility),
                  render_metered_usd=str(render_cost), contact_metered_usd=str(contact_cost),
                  total_metered_usd=str(render_cost + contact_cost))
    reference = work / "delivery/native-references.tar.gz"
    native_reference = dict(
        validation=read(work / "native-references-v1/validation.json"),
        archive=dict(volume=VOLUME, path=f"{PREFIX}/{reference.name}", **archive_identity(reference)),
    )
    return dict(totals=totals, shards=bank, other_render_attempts=attempts, native_reference=native_reference,
                native=cases, static_grounding=scans, metering=costs + contact_costs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "billing", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    with args.out.open("x") as stream:
        json.dump(summarize(args.work, args.billing), stream, indent=2, allow_nan=False)
        stream.write("\n")
