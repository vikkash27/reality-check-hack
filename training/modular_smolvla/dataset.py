"""Materialize an audited action-only derivative of an F LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import get_feature_stats

ABSOLUTE = "post_action_absolute_commanded_joint_targets_rad_and_absolute_gripper"
INCREMENTS = "verified_applied_commanded_joint_increments_rad_and_absolute_gripper"
REAL_PROXY = "real_achieved_proxy_increments"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def signed_frames(train, entry):
    path = (train / entry["raw_frames_file"]).resolve()
    if not path.is_relative_to(train.resolve()) or digest(path) != entry["raw_frames_sha256"]:
        raise ValueError(f"Unverified replay provenance for {entry['episode_id']}")
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def action_arrays(train, entry):
    if entry.get("split") != "train" or entry.get("test_fixture") is True:
        raise ValueError(f"Train provenance includes ineligible episode {entry['episode_id']}")
    if not all(entry.get(key) is True for key in ("accepted", "success", "replay_verified")) or entry.get("protective_stop"):
        raise ValueError(f"Missing success or replay gate in episode {entry['episode_id']}")
    if entry.get("source") == "simulator_teacher":
        provenance = "sim_commanded_increments"
    elif entry.get("action_provenance") == REAL_PROXY:
        provenance = REAL_PROXY
    else:
        raise ValueError(f"Unknown action provenance in episode {entry['episode_id']}")
    frames = signed_frames(train, entry)
    if len(frames) != entry["frames"] or not frames:
        raise ValueError(f"Frame count disagrees in episode {entry['episode_id']}")

    state = np.array([row["observation_state"] for row in frames], dtype=np.float64)
    targets = np.array([row["command_target"] for row in frames], dtype=np.float64)
    applied = np.array([row["applied_increment"] for row in frames], dtype=np.float64)
    for matrix in (state, targets, applied):
        if matrix.shape != (len(frames), 7) or not np.isfinite(matrix).all():
            raise ValueError(f"Expected {len(frames)} finite seven-channel rows")
    timestamps = np.array([row["timestamp"] for row in frames])
    if not np.allclose(timestamps, np.arange(len(frames)) / 20, rtol=0, atol=1e-6):
        raise ValueError("Misaligned source timestamps")
    if any(row["frame_index"] != index or row["status"] != "applied" for index, row in enumerate(frames)):
        raise ValueError("Invalid source frame index or replay status")
    previous = np.vstack([entry["initial_command_target"], targets[:-1, :6]])
    np.testing.assert_allclose(targets[:, :6] - previous, applied[:, :6], atol=1e-6, rtol=0)
    np.testing.assert_allclose(targets[:, 6], applied[:, 6], atol=1e-6, rtol=0)
    if np.max(np.abs(applied[:, :6])) > 0.050001 or np.any((applied[:, 6] < 0) | (applied[:, 6] > 1)):
        raise ValueError("Applied command outside the physical per-row boundary")
    return state.astype(np.float32), targets.astype(np.float32), applied.astype(np.float32), provenance


def replace_data(source, output, arrays, offsets, used):
    indexed = np.concatenate(arrays, axis=0)
    for file in sorted(source.glob("data/**/*.parquet")):
        reader = pq.ParquetFile(file)
        destination = output / file.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(destination, reader.schema_arrow, compression="snappy") as writer:
            for batch in reader.iter_batches(batch_size=64):
                episode = batch["episode_index"].to_numpy()
                frame = batch["frame_index"].to_numpy()
                if (episode < 0).any() or (episode >= len(offsets) - 1).any():
                    raise ValueError("Dataset episode index outside provenance")
                row = offsets[episode] + frame
                if (frame < 0).any() or (row >= offsets[episode + 1]).any():
                    raise ValueError("Dataset frame index outside provenance")
                if used[row].any() or len(np.unique(row)) != len(row):
                    raise ValueError("Duplicate dataset row")
                used[row] = True
                np.testing.assert_array_equal(batch["index"].to_numpy(), row)
                np.testing.assert_allclose(batch["timestamp"].to_numpy(), frame / 20, atol=4e-6, rtol=0)
                for feature, expected in (("observation.state", indexed[row, :7]), ("action", indexed[row, 7:14])):
                    np.testing.assert_allclose(np.array(batch[feature].to_pylist()), expected, atol=3e-7, rtol=0)
                slot = reader.schema_arrow.get_field_index("action")
                actions = pa.array(indexed[row, 14:].tolist(), type=reader.schema_arrow.field(slot).type)
                clean = pa.Table.from_batches([batch]).set_column(slot, reader.schema_arrow.field(slot), actions)
                writer.write_table(clean)


def replace_episode_stats(source, output, stats):
    for file in sorted(source.glob("meta/episodes/**/*.parquet")):
        table = pq.read_table(file)
        indices = table["episode_index"].to_pylist()
        for column in table.column_names:
            if not column.startswith("stats/action/"):
                continue
            key = column.rsplit("/", 1)[1]
            slot = table.schema.get_field_index(column)
            values = [stats[index][key].tolist() for index in indices]
            table = table.set_column(slot, table.schema.field(slot), pa.array(values, type=table.schema.field(slot).type))
        destination = output / file.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, destination)


def derive(source_root, output_root, manifest_sha):
    source = source_root / "train"
    manifest = source / "provenance/episodes.json"
    conversion = read_json(source_root / "conversion.json")
    partition = conversion["partitions"]["train"]
    if (conversion["test_fixture"] or conversion["fps"] != 20 or conversion["action_semantics"] != ABSOLUTE
            or digest(manifest) != manifest_sha or partition["manifest_sha256"] != manifest_sha):
        raise ValueError("Only action-history-certified F training partitions are eligible")
    entries = sorted(read_json(manifest), key=lambda row: row["lerobot_episode_index"])
    info = read_json(source / "meta/info.json")
    if info["codebase_version"] != "v3.0" or info["fps"] != 20 or len(entries) != partition["episodes"]:
        raise ValueError("Expected the certified LeRobot v3 partition")
    arrays, episode_stats, source_counts = [], [], {}
    for index, row in enumerate(entries):
        if row["lerobot_episode_index"] != index:
            raise ValueError("LeRobot episode indices differ from the signed manifest")
        state, absolute, applied, provenance = action_arrays(source, row)
        arrays.append(np.concatenate([state, absolute, applied], axis=1))
        episode_stats.append(get_feature_stats(applied, axis=0, keepdims=False))
        source_counts[provenance] = source_counts.get(provenance, 0) + 1
    offsets = np.cumsum([0, *[len(array) for array in arrays]])
    if offsets[-1] != info["total_frames"] or offsets[-1] != partition["frames"]:
        raise ValueError("Training frame totals disagree")
    output_root.mkdir(parents=True, exist_ok=False)
    split = output_root / "train"
    used = np.zeros(int(offsets[-1]), dtype=bool)
    replace_data(source, split, arrays, offsets, used)
    if not used.all():
        raise ValueError("Dataset rows missing from the derived action parquet files")
    replace_episode_stats(source, split, episode_stats)
    for path in ("meta/info.json", "meta/tasks.parquet", "provenance/episodes.json"):
        target = split / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / path, target)
    aggregate = read_json(source / "meta/stats.json")
    stats = get_feature_stats(np.concatenate([arr[:, 14:] for arr in arrays]), axis=0, keepdims=False)
    aggregate["action"] = {name: value.tolist() for name, value in stats.items()}
    (split / "meta/stats.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    conversion["partitions"] = {"train": {**partition, "root": str(split)}}
    conversion["source_action_semantics"] = ABSOLUTE
    conversion["action_semantics"] = INCREMENTS
    conversion["source_conversion_sha256"] = digest(source_root / "conversion.json")
    conversion["action_provenance_counts"] = source_counts
    conversion["uses_source_videos"] = (source / "videos").is_dir()
    conversion["action_stats_sha256"] = digest(split / "meta/stats.json")
    (output_root / "conversion.json").write_text(json.dumps(conversion, indent=2) + "\n")
    return conversion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("manifest_sha")
    args = parser.parse_args()
    print(json.dumps(derive(args.source_root, args.output_root, args.manifest_sha), indent=2))
