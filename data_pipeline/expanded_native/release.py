"""Assemble verified train-only demonstration shards and audit learner readback."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.expanded_native.collect import verify_loader
from data_pipeline.public_curriculum.collect import write
from training.playground_fit_data import sha256
from training.transfer_fit_data import read


def exclusion_index(frozen_index, held_out):
    frozen = json.loads(frozen_index.read_text())
    frozen_seeds = set(frozen["selected_train_seeds"])
    if len(frozen_seeds) != 300:
        raise ValueError("Expected the frozen 300-layout membership index")
    paths = [
        (frozen_index, [ep for shard in frozen["shards"] for ep in shard["episodes"]])
    ]
    for path in held_out:
        doc = json.loads(path.read_text())
        key = next(key for key in ("cases", "parents", "attempts") if key in doc)
        paths.append((path, doc[key]))
    seeds, hashes, sources = set(), set(), []
    for path, rows in paths:
        source_seeds = {row["seed"] for row in rows}
        source_hashes = {
            row["initial_hash"] if "initial_hash" in row else row["physics"]
            for row in rows
            if "initial_hash" in row or "physics" in row
        }
        seeds.update(source_seeds)
        hashes.update(source_hashes)
        sources.append(
            {
                "name": f"{path.parent.name}/{path.name}",
                "sha256": sha256(path),
                "seeds": len(source_seeds),
                "reset_fingerprints": len(source_hashes),
            }
        )
    return seeds | frozen_seeds, hashes, sources


def assemble(output, shards, validation, frozen_index, held_out=(), audits=()):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    excluded_seeds, excluded_hashes, exclusions = exclusion_index(
        frozen_index, held_out
    )
    audited = {}
    for path in audits:
        audit = json.loads(path.read_text())
        for identity, verdicts in audit["shards"].items():
            # Empty training manifests can be identical for separate all-failed
            # shards. Their distinct diagnostic reports remain part of identity.
            identity = (identity, verdicts["report_sha256"])
            if identity in audited:
                raise ValueError(f"Duplicate independent audit for {identity}")
            audited[identity] = (verdicts, sha256(path))
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "release"
        stage.mkdir()
        sources, episodes, windows, groups, names, attempts, pairs = (
            [],
            {},
            [],
            set(),
            set(),
            [],
            [],
        )
        seen_seeds, reset_groups = set(), {}
        for shard in shards:
            manifest_path = shard / "manifest.json"
            report = json.loads((shard / "report.json").read_text())
            manifest = json.loads(manifest_path.read_text())
            manifest_sha = sha256(manifest_path)
            if (
                report["manifest_sha256"] != manifest_sha
                or len(manifest["windows"]) != report["windows"]
            ):
                raise ValueError(f"Wrong report or manifest identity in {shard}")
            new_groups = {r["scene_group"] for r in report["episodes"]}
            new_hashes = {r["initial_hash"] for r in report["episodes"]}
            if (
                groups.intersection(new_groups)
                or seen_seeds.intersection(report["seeds"])
                or excluded_seeds.intersection(report["seeds"])
                or excluded_hashes.intersection(new_hashes)
            ):
                raise ValueError(
                    f"Overlapping scene lease, excluded seed or reset in {shard}"
                )
            groups.update(new_groups)
            seen_seeds.update(report["seeds"])
            for episode in report["episodes"]:
                group = episode["scene_group"]
                if reset_groups.setdefault(episode["initial_hash"], group) != group:
                    raise ValueError(
                        f"Identical reset assigned to separate groups in {shard}"
                    )
            source_episodes = manifest["source"]["episodes"]
            reported = {ep["parent"] for ep in report["episodes"] if ep["accepted"]}
            all_parents = [ep["parent"] for ep in report["episodes"]]
            if (
                len(all_parents) != len(set(all_parents))
                or set(source_episodes) != reported
                or {row["parent"] for row in manifest["windows"]} != reported
                or len(reported) != report["accepted"]
            ):
                raise ValueError(f"Accepted episode membership mismatch: {shard}")
            admitted = set(source_episodes)
            verdicts, audit_sha = None, None
            if audits:
                audit_identity = (manifest_sha, sha256(shard / "report.json"))
                if audit_identity not in audited:
                    raise ValueError(f"Missing independent audit for {shard}")
                verdicts, audit_sha = audited[audit_identity]
                if verdicts["report_sha256"] != sha256(shard / "report.json"):
                    raise ValueError(f"Independent audit report identity mismatch: {shard}")
                if set(verdicts["episodes"]) != admitted:
                    raise ValueError(f"Independent audit membership mismatch: {shard}")
                for episode in report["episodes"]:
                    if not episode["accepted"]:
                        continue
                    verdict = verdicts["episodes"].get(episode["parent"])
                    if verdict is None or verdict["trajectory_sha256"] != episode["trajectory_sha256"]:
                        raise ValueError(f"Missing or mismatched trajectory audit: {episode['parent']}")
                    trajectory = (shard / episode["trajectory"]).resolve()
                    if not trajectory.is_relative_to(shard.resolve()) or sha256(trajectory) != verdict["trajectory_sha256"]:
                        raise ValueError(f"Audited trajectory bytes changed: {episode['parent']}")
                    if not verdict["accepted"]:
                        admitted.remove(episode["parent"])
            selected_windows = [row for row in manifest["windows"] if row["parent"] in admitted]
            for row in selected_windows:
                ep = source_episodes[row["parent"]]
                if (
                    not ep["replayed"]
                    or not ep["physical"]["accepted"]
                    or not ep["physical"]["released"]
                ):
                    raise ValueError(
                        f"Missing accepted physical episode for {row['file']}"
                    )
                name = row["file"]
                if (
                    name in names
                    or Path(name).name != name
                    or not name.endswith(".npz")
                ):
                    raise ValueError(f"Invalid or duplicate training window {name}")
                names.add(name)
                shutil.copyfile(shard / name, stage / name)
            for row in report["episodes"]:
                if row["accepted"] and row["parent"] not in admitted:
                    row = dict(
                        row,
                        accepted=False,
                        rejection="independent_audit: " + str(verdicts["episodes"][row["parent"]]["rejection"]),
                        original_windows=row["windows"],
                        windows=0,
                    )
                if verdicts and row["parent"] in verdicts["episodes"]:
                    row = dict(row, independent_audit=verdicts["episodes"][row["parent"]])
                if row["accepted"] and (
                    row["substep_peaks"]["tcp_force_n"] > 150 or row["protective_stop"]
                ):
                    raise ValueError(f"Force safety failed for {row['parent']}")
                attempts.append(row)
            windows.extend(selected_windows)
            episodes.update({key: value for key, value in source_episodes.items() if key in admitted})
            pairs.extend(pair for pair in report.get("pairs", []) if set(pair["branches"]) <= admitted)
            remote_receipt_path = shard.parent.parent / "receipt.json"
            provenance = manifest["source"]
            source = {
                "shard": shard.name,
                "manifest_sha256": manifest_sha,
                "code_revision": provenance.get("code_revision"),
                "source_sha256": provenance.get("source_sha256", {}),
                "runtime": {
                    key: value
                    for key, value in provenance.get("runtime", {}).items()
                    if key != "engine_dir"
                },
            }
            if audit_sha:
                source["independent_audit_sha256"] = audit_sha
            if remote_receipt_path.is_file():
                receipt = json.loads(remote_receipt_path.read_text())
                if (
                    receipt["status"] != "completed"
                    or receipt["dataset"]["manifest_sha256"] != manifest_sha
                ):
                    raise ValueError(f"Cloud receipt does not identify {shard}")
                source.update(
                    archive=receipt["archive"],
                    cloud_receipt_sha256=sha256(remote_receipt_path),
                )
            sources.append(source)
        if not windows:
            raise ValueError("Release has no admitted training windows")
        prefix = json.loads((validation / "manifest.json").read_text())
        reference_groups = {r["scene_group"] for r in prefix["windows"]}
        if any(r["scene_group"] in reference_groups for r in windows):
            raise ValueError("Scene group overlaps the frozen loader reference")
        write(
            stage / "manifest.json",
            {
                "source": {
                    "input_shards": sources,
                    "frozen_index_sha256": sha256(frozen_index),
                    "episodes": episodes,
                    "exclusions": exclusions,
                    "fps": 20,
                    "horizon": 16,
                    "camera_order": ["wrist", "left", "right"],
                },
                "windows": windows,
            },
        )
        check = verify_loader(stage, windows, validation)
        combined, arrays, readback_sources = read([validation, stage])
        if len(arrays) != len(combined):
            raise ValueError("Training loader did not read every manifest row")
        check["transfer_loader_windows"] = len(arrays)
        check["transfer_loader_sources"] = len(readback_sources)
        coverage = Counter(
            (r["object_id"], r["posture"], r["family"], r["accepted"]) for r in attempts
        )
        write(
            stage / "report.json",
            {
                "manifest_sha256": sha256(stage / "manifest.json"),
                "n_accepted": len(episodes),
                "n_attempted": len(attempts),
                "n_windows": len(windows),
                "n_admitted_scene_groups": len({r["scene_group"] for r in windows}),
                "max_admitted_substep_tcp_force_n": max(
                    r["substep_peaks"]["tcp_force_n"] for r in attempts if r["accepted"]
                ),
                "input_shards": sources,
                "exclusions": exclusions,
                "loader": check,
                "window_start_phases": dict(
                    Counter(row.get("phase", "unlabelled") for row in windows)
                ),
                "pairs": pairs,
                "attempts": attempts,
                "coverage": [
                    {
                        "object_id": obj,
                        "posture": pose,
                        "family": family,
                        "admitted": coverage[obj, pose, family, True],
                        "attempted": sum(
                            coverage[obj, pose, family, v] for v in (True, False)
                        ),
                    }
                    for obj, pose, family in sorted({key[:3] for key in coverage})
                ],
            },
        )
        os.rename(stage, output)
    return json.loads((output / "report.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--frozen-index", type=Path, required=True)
    parser.add_argument("--held-out", "--exclude", type=Path, action="append", default=[])
    parser.add_argument("--audit", type=Path, action="append", default=[])
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    report = assemble(
        args.out, args.shards, args.validation, args.frozen_index, args.held_out, args.audit
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("manifest_sha256", "n_accepted", "n_attempted", "n_windows")
            }
        )
    )
