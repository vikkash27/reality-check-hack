"""UR12e dataset plug for standalone ``flux-action`` training and audited batch inspection.

Implements the ``TrainConfig.dataset = "training.ur12e_dataset_plug:build_ur12e_dataset"``
callable contract documented in ``black-forest-labs/flux-action/docs/embodiments.md``:
  - Receives ``(config, seed, epoch, rank, world_size, num_workers, windows_per_rank,
    skip_batches, grad_accumulation)`` and returns an iterable dataset with
    ``batches_per_rank`` yielding training windows:
      * ``images.wrist``, ``images.left``, ``images.right``: uint8 ``(chunk_size+1, 3, H, W)``
      * optional ``images.goal_*`` for 6-view goal-conditioned runs (only when
        explicitly verified goal frames are provided)
      * ``state``: float32 ``(7,)``
      * ``action``: float32 ``(chunk_size, 7)`` — pre-converted event increments
        (marked ``real_achieved_proxy_increments`` for real data or
        ``sim_commanded_increments`` for simulator data) with upstream
        ``action_parameterization == "absolute"`` (no double-differencing!)
      * ``task``: instruction string
      * ``window_seed``: deterministic int
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from training.ur12e_contract import (
    DEFAULT_HOME_TOL_RAD,
    EpisodeFilterDecision,
    build_event_action_rows,
    filter_episode_for_training,
)


def load_filtered_manifest(
    manifest_path: str | Path,
    *,
    chunk_size: int = 16,
    split: str = "train",
    require_home_start: bool = True,
    allow_off_home_trim: bool = False,
    reject_human_in_workspace: bool = False,
    max_clipped_frac: float = 0.25,
) -> dict[str, Any]:
    """Load DATA-01's ``episode_manifest.json`` and partition episodes into accepted/rejected."""
    path = Path(manifest_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("episodes"), list):
        raise ValueError(f"Expected DATA-01 episode_manifest.json with 'episodes' list: {path}")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    min_frames = chunk_size + 1

    for ep in raw["episodes"]:
        decision: EpisodeFilterDecision = filter_episode_for_training(
            ep,
            min_frames=min_frames,
            require_split=split,
            require_home_start=require_home_start,
            home_tol_rad=DEFAULT_HOME_TOL_RAD,
            allow_off_home_trim=allow_off_home_trim,
            reject_human_in_workspace=reject_human_in_workspace,
            max_clipped_frac=max_clipped_frac,
        )
        if decision.accepted:
            entry = dict(ep)
            entry["valid_start_frame"] = decision.start_frame
            entry["n_valid_windows"] = int(ep["frames"]) - decision.start_frame - chunk_size
            accepted.append(entry)
        else:
            rejected.append({
                "episode_index": ep.get("episode_index"),
                "split": ep.get("split"),
                "reasons": list(decision.reasons),
            })

    return {
        "repo": raw.get("repo"),
        "revision": raw.get("revision"),
        "split": split,
        "chunk_size": chunk_size,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
    }


def inspect_audited_numeric_batch(npz_path: str | Path) -> dict[str, Any]:
    """Inspect DATA-01's ``training_batch.npz`` numeric batch without assuming gripper rescaling."""
    import numpy as np

    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audited numeric batch not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        keys = sorted(data.files)
        required = {
            "episode_index",
            "frame_index",
            "obs_state_joints",
            "event_increments",
            "clipped_mask",
        }
        missing = sorted(required - set(keys))
        if missing:
            raise ValueError(f"Audited batch missing required keys: {missing}")

        joints = np.asarray(data["obs_state_joints"], dtype=np.float32)
        increments = np.asarray(data["event_increments"], dtype=np.float32)
        clipped = np.asarray(data["clipped_mask"], dtype=bool)
        if joints.ndim != 2 or joints.shape[1] != 6:
            raise ValueError(f"obs_state_joints must be (B, 6), got {joints.shape}")
        if increments.ndim != 3 or increments.shape[0] != joints.shape[0] or increments.shape[2] != 6:
            raise ValueError(f"event_increments must be (B, H, 6), got {increments.shape}")
        if not (np.isfinite(joints).all() and np.isfinite(increments).all()):
            raise ValueError("Audited batch contains non-finite values")
        max_abs_inc = float(np.abs(increments).max())
        if max_abs_inc > 0.05 + 1e-6:
            raise ValueError(f"Audited batch event_increments exceed 0.05 rad step limit: {max_abs_inc}")

        warnings: list[str] = [
            "Real dataset increments are proxy labels derived from achieved next states (action[t,:6]==state[t+1,:6]).",
        ]
        if "obs_gripper_sim_scale" in keys or "gripper_target_sim_scale" in keys:
            warnings.append(
                "Batch contains *_sim_scale gripper arrays (rescaled by 1/0.8 in DATA-01 prototype); "
                "do not infer physical gripper calibration from open maxima alone—verify against sim/real replay."
            )

        return {
            "path": str(path),
            "batch_size": int(joints.shape[0]),
            "horizon": int(increments.shape[1]),
            "keys": keys,
            "max_abs_increment_rad": max_abs_inc,
            "clipped_fraction": float(clipped.mean()),
            "unique_episodes": sorted({int(e) for e in data["episode_index"].tolist()}),
            "label_provenance": "real_achieved_proxy_increments",
            "warnings": warnings,
        }


def build_ur12e_dataset(config, **loader_kwargs):
    """BFL trainer entry point. Training dependencies stay outside policy imports."""
    from training.visual_windows import AuditedWindows

    return AuditedWindows(config, **loader_kwargs)
