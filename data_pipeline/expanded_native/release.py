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
        paths.append((path, doc["cases"] if "cases" in doc else doc["parents"]))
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


def assemble(output, shards, validation, frozen_index, held_out=()):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    excluded_seeds, excluded_hashes, exclusions = exclusion_index(
        frozen_index, held_out
    )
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
            for row in manifest["windows"]:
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
                if row["accepted"] and (
                    row["substep_peaks"]["tcp_force_n"] > 150 or row["protective_stop"]
                ):
                    raise ValueError(f"Force safety failed for {row['parent']}")
                attempts.append(row)
            windows.extend(manifest["windows"])
            episodes.update(source_episodes)
            pairs.extend(report.get("pairs", []))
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
    parser.add_argument("--held-out", type=Path, action="append", default=[])
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    report = assemble(
        args.out, args.shards, args.validation, args.frozen_index, args.held_out
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("manifest_sha256", "n_accepted", "n_attempted", "n_windows")
            }
        )
    )
