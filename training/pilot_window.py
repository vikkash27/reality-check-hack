"""Export one audited UR12e visual batch and its provenance for a GPU smoke."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from data_pipeline.command_labels import CONTRACT_ID, FPS, JOINT_STEP_LIMIT
from training.modal_pilot import PINNED_DATASET_REPO, PINNED_DATASET_SHA
from training.ur12e_contract import compute_train_only_normalization
from training.ur12e_dataset_plug import build_ur12e_dataset

CAMERA_KEYS = ("images.wrist", "images.left", "images.right")
CHUNK_SIZE = 16


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_pilot_window(
    data_root: Path, audit_dir: Path, output: Path, *, seed: int = 0, runtime_image: str | None = None
) -> dict:
    """Use the first sample from the audited loader's single-rank batch schedule."""
    import numpy as np

    if output.exists():
        raise FileExistsError(f"Pilot output already exists: {output}")
    audit_path = audit_dir / "audit_report.json"
    labels_path = audit_dir / "labels.npz"
    episodes_path = audit_dir / "episode_manifest.json"
    audit = json.loads(audit_path.read_text())
    identity = audit["dataset"]
    if (identity["repo"], identity["resolved_revision"], identity["fps"]) != (
        PINNED_DATASET_REPO, PINNED_DATASET_SHA, FPS
    ):
        raise ValueError("Expected the pinned 20 Hz DATA-01 audit")

    config = SimpleNamespace(
        source_root=data_root, index_dir=audit_dir, visits_per_epoch=1,
        policy={"chunk_size": CHUNK_SIZE, "camera_keys": CAMERA_KEYS, "action_parameterization": "absolute"},
    )
    dataset = build_ur12e_dataset(
        config, seed=seed, epoch=0, rank=0, world_size=1, num_workers=1,
        windows_per_rank=1, skip_batches=0, grad_accumulation=1,
    )
    if dataset.fps != FPS:
        raise ValueError("Local video metadata does not match the audited frame rate")
    # Match AuditedWindows' first epoch/rank/batch/slot while retaining the source row.
    draw = int.from_bytes(hashlib.sha256(f"{seed}/0/0/0/0".encode()).digest()[:8], "big")
    position = int(dataset.starts[draw % len(dataset.starts)])
    sample = dataset.window(position, draw % (2**62))
    arrays = {name: sample[name].numpy()[None, ...] for name in ("state", "action", *CAMERA_KEYS)}
    arrays["task"] = np.array([sample["task"]], dtype=np.str_)
    arrays["window_seed"] = np.array([sample["window_seed"]], dtype=np.int64)

    for name, shape in (("state", (1, 7)), ("action", (1, CHUNK_SIZE, 7))):
        values = arrays[name]
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Expected finite float32 {name} with shape {shape}")
    action = arrays["action"]
    if (np.abs(action[..., :6]).max() > np.float32(JOINT_STEP_LIMIT)
            or (action[..., 6] < 0).any() or (action[..., 6] > 1).any()):
        raise ValueError("Pilot actions exceed the joint increment or gripper opening bounds")
    for key in CAMERA_KEYS:
        if arrays[key].shape != (1, CHUNK_SIZE + 1, 3, 360, 640) or arrays[key].dtype != np.uint8:
            raise ValueError(f"Expected {CHUNK_SIZE + 1} uint8 RGB frames at 640×360 for {key}")

    with np.load(labels_path, allow_pickle=False) as labels:
        usable_train = labels["usable"] & (labels["split"] == 0)
    normalization = compute_train_only_normalization(
        dataset.state[usable_train].tolist(), dataset.action[usable_train].tolist(),
    )
    for name in ("state", "action"):
        for q in ("q01", "q99"):
            arrays[f"{name}_{q}"] = np.array(normalization[name][q], dtype=np.float32)

    episode_index = int(dataset.episode[position])
    episode = next(
        entry for entry in json.loads(episodes_path.read_text()) if entry["episode_index"] == episode_index
    )
    frame_index = int(dataset.frame[position])
    metadata = {
        "format_version": 1,
        "dataset": identity,
        "label_contract": CONTRACT_ID,
        "label_provenance": normalization["label_provenance"],
        "action_parameterization": "absolute",
        "camera_keys": list(CAMERA_KEYS),
        "episode_index": episode_index,
        "source_path": episode["source_path"],
        "source_sha": episode["source_sha"],
        "lineage": episode["lineage"],
        "split": episode["split"],
        "frame_index": frame_index,
        "last_rgb_frame_index": frame_index + CHUNK_SIZE,
        "episode_time_s": frame_index / FPS,
        "seed": seed,
        "window_seed": sample["window_seed"],
        "instruction": sample["task"],
        "valid_training_starts": int(len(dataset.starts)),
        "normalization": normalization,
        "runtime_image": runtime_image,
        "audit_sha256": {path.name: _sha256(path) for path in (audit_path, episodes_path, labels_path)},
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype),
                   "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
            for name, value in arrays.items()
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "batch"
        stage.mkdir()
        np.savez_compressed(stage / "window.npz", **arrays)
        metadata["npz_sha256"] = _sha256(stage / "window.npz")
        (stage / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage.rename(output)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for the NPZ and provenance")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runtime-image", help="Optional producer runtime image digest for provenance")
    args = parser.parse_args()
    metadata = export_pilot_window(
        args.data_root, args.audit_dir, args.output, seed=args.seed, runtime_image=args.runtime_image,
    )
    print(json.dumps({"output": str(args.output), "npz_sha256": metadata["npz_sha256"]}))


if __name__ == "__main__":
    main()
