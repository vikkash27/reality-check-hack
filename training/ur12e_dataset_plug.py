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

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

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


def _deterministic_u64(*parts: Any) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


class UR12eWindowIterableDataset:
    """Resumable iterable dataset yielding UR12e training windows for ``flux_action.training.trainer``.

    Requires a materialized local LeRobot v3 directory (with decoded video streams) plus
    DATA-01's audited ``episode_manifest.json``. Kept lazy on ``torch``/``pyarrow``/``av``
    imports so contract checks run in stdlib-only environments.
    """

    def __init__(
        self,
        *,
        source_root: str | Path,
        episode_manifest: str | Path,
        chunk_size: int,
        camera_keys: tuple[str, ...],
        seed: int,
        epoch: int,
        rank: int,
        world_size: int,
        windows_per_rank: int,
        skip_batches: int,
        grad_accumulation: int,
        visits_per_epoch: int = 1,
        action_semantics: str = "event_increments",
        require_home_start: bool = True,
        allow_off_home_trim: bool = False,
        gripper_scale: float = 1.0,
        gripper_offset: float = 0.0,
    ) -> None:
        self.source_root = Path(source_root)
        self.chunk_size = int(chunk_size)
        self.camera_keys = tuple(camera_keys)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.windows_per_rank = int(windows_per_rank)
        self.skip_batches = int(skip_batches)
        self.grad_accumulation = int(grad_accumulation)
        self.action_semantics = action_semantics
        self.gripper_scale = float(gripper_scale)
        self.gripper_offset = float(gripper_offset)

        filtered = load_filtered_manifest(
            episode_manifest,
            chunk_size=self.chunk_size,
            split="train",
            require_home_start=require_home_start,
            allow_off_home_trim=allow_off_home_trim,
        )
        self.episodes = filtered["accepted"]
        if not self.episodes:
            raise ValueError(
                f"No eligible training episodes remained after filtering {episode_manifest} "
                f"(rejected={filtered['rejected_count']})"
            )
        total_visits = len(self.episodes) * max(1, int(visits_per_epoch))
        per_step = self.world_size * self.windows_per_rank * self.grad_accumulation
        n_updates = max(1, total_visits // max(1, per_step))
        self.batches_per_rank = n_updates * self.grad_accumulation

    def _load_episode_arrays(self, episode_index: int) -> tuple[Any, Any, dict[str, Any]]:
        import numpy as np
        import pyarrow.parquet as pq

        info = json.loads((self.source_root / "meta/info.json").read_text(encoding="utf-8"))
        ep_meta_rows = []
        for p in sorted((self.source_root / "meta/episodes").rglob("*.parquet")):
            ep_meta_rows.extend(pq.read_table(p).to_pylist())
        meta = next((r for r in ep_meta_rows if int(r["episode_index"]) == episode_index), None)
        if meta is None:
            raise KeyError(f"Episode {episode_index} missing from {self.source_root / 'meta/episodes'}")

        data_file = self.source_root / info["data_path"].format(
            chunk_index=meta["data/chunk_index"],
            file_index=meta["data/file_index"],
        )
        table = pq.read_table(data_file, columns=["episode_index", "observation.state", "action"])
        ep_col = table["episode_index"].to_numpy()
        part = table.filter(ep_col == episode_index)
        states = np.asarray(part["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(part["action"].to_pylist(), dtype=np.float32)
        return states, actions, {"info": info, "meta": meta}

    def _decode_video_slice(self, video_path: Path, first_frame: int, num_frames: int) -> Any:
        import av
        import numpy as np
        import torch

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Missing video stream {video_path}; download dataset videos before GPU training"
            )
        frames = []
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                if idx < first_frame:
                    continue
                if idx >= first_frame + num_frames:
                    break
                arr = frame.to_ndarray(format="rgb24")
                frames.append(np.transpose(arr, (2, 0, 1)))
        if len(frames) != num_frames:
            raise ValueError(
                f"Decoded {len(frames)} frames from {video_path} starting at {first_frame}, expected {num_frames}"
            )
        return torch.from_numpy(np.stack(frames, axis=0).astype(np.uint8))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        import torch

        for batch_idx in range(self.skip_batches, self.batches_per_rank):
            for win_idx in range(self.windows_per_rank):
                draw = _deterministic_u64(self.seed, self.epoch, self.rank, batch_idx, win_idx)
                ep = self.episodes[draw % len(self.episodes)]
                ep_idx = int(ep["episode_index"])
                states, actions_abs, meta_bundle = self._load_episode_arrays(ep_idx)
                start_lo = int(ep["valid_start_frame"])
                n_valid = max(1, len(states) - start_lo - self.chunk_size)
                t0 = start_lo + ((draw >> 16) % n_valid)

                if self.action_semantics == "event_increments":
                    event_rows, _ = build_event_action_rows(
                        actions_abs.tolist(),
                        gripper_scale=self.gripper_scale,
                        gripper_offset=self.gripper_offset,
                    )
                    window_actions = torch.tensor(
                        event_rows[t0 : t0 + self.chunk_size], dtype=torch.float32
                    )
                elif self.action_semantics == "absolute_joint_targets":
                    window_actions = torch.from_numpy(actions_abs[t0 : t0 + self.chunk_size].copy())
                else:
                    raise ValueError(f"Unsupported action_semantics: {self.action_semantics!r}")

                window: dict[str, Any] = {
                    "state": torch.from_numpy(states[t0].copy()),
                    "action": window_actions,
                    "task": str(ep.get("task_id", "")),
                    "window_seed": int(draw & ((1 << 62) - 1)),
                }
                info, meta = meta_bundle["info"], meta_bundle["meta"]
                fps = int(info["fps"])
                for cam_key in self.camera_keys:
                    short = cam_key.removeprefix("images.")
                    feature = f"observation.images.{short}"
                    prefix = f"videos/{feature}"
                    vid_rel = info["video_path"].format(
                        video_key=feature,
                        chunk_index=meta[f"{prefix}/chunk_index"],
                        file_index=meta[f"{prefix}/file_index"],
                    )
                    ep_start_frame = int(round(float(meta[f"{prefix}/from_timestamp"]) * fps))
                    window[cam_key] = self._decode_video_slice(
                        self.source_root / vid_rel,
                        ep_start_frame + t0,
                        self.chunk_size + 1,
                    )
                yield window


def build_ur12e_dataset(config: Any, **loader_kwargs: Any) -> UR12eWindowIterableDataset:
    """Entry point for ``TrainConfig.dataset = 'training.ur12e_dataset_plug:build_ur12e_dataset'``."""
    policy_cfg = config.policy if isinstance(config.policy, Mapping) else {}
    return UR12eWindowIterableDataset(
        source_root=config.source_root,
        episode_manifest=Path(config.index_dir) / "episode_manifest.json",
        chunk_size=int(policy_cfg.get("chunk_size", 16)),
        camera_keys=tuple(policy_cfg.get("camera_keys", ("images.wrist", "images.left", "images.right"))),
        seed=loader_kwargs["seed"],
        epoch=loader_kwargs["epoch"],
        rank=loader_kwargs["rank"],
        world_size=loader_kwargs["world_size"],
        windows_per_rank=loader_kwargs["windows_per_rank"],
        skip_batches=loader_kwargs["skip_batches"],
        grad_accumulation=loader_kwargs["grad_accumulation"],
        visits_per_epoch=int(getattr(config, "visits_per_epoch", 1)),
        action_semantics=str(policy_cfg.get("ur12e_action_semantics", "event_increments")),
    )
