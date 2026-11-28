"""Train on contiguous, usable DATA-01 rows and the matching real camera frames."""
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from data_pipeline.command_labels import CONTRACT_ID


def rgb_window(video, start_time, length, fps):
    frames = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        first = round(start_time * fps)
        container.seek(int(start_time / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            position = round(float(frame.pts * stream.time_base) * fps)
            if position < first:
                continue
            if position != first + len(frames):
                raise ValueError(f"Frame gap in {video} at {position}")
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == length:
                break
    if len(frames) != length:
        raise ValueError(f"Incomplete visual window in {video}")
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()


class AuditedWindows(IterableDataset):
    def __init__(self, config, *, seed, epoch, rank, world_size, num_workers,
                 windows_per_rank, skip_batches, grad_accumulation):
        super().__init__()
        self.seed, self.epoch, self.rank = seed, epoch, rank
        self.num_workers, self.windows_per_rank = num_workers, windows_per_rank
        self.skip_batches = skip_batches
        self.horizon = int(config.policy["chunk_size"])
        self.camera_keys = tuple(config.policy["camera_keys"])
        if self.camera_keys != ("images.wrist", "images.left", "images.right"):
            raise ValueError("The audited real dataset supports the three current camera views")
        if config.policy.get("action_parameterization", "absolute") != "absolute":
            raise ValueError("DATA-01 labels are already target increments")

        audit = Path(config.index_dir)
        report = json.loads((audit / "audit_report.json").read_text())
        if report["contract"] != CONTRACT_ID or not isinstance(report["speed_check"], dict):
            raise ValueError("Build DATA-01 labels with the pinned engine speed check")
        self.root = Path(config.source_root)
        info = json.loads((self.root / "meta/info.json").read_text())
        self.fps, self.video_path = info["fps"], info["video_path"]
        self.meta = {e["episode_index"]: e for e in pq.read_table(self.root / "meta/episodes").to_pylist()}
        episodes = json.loads((audit / "episode_manifest.json").read_text())
        self.instructions = {e["episode_index"]: e["instruction"] for e in episodes if e["split"] == "train"}
        with np.load(audit / "labels.npz", allow_pickle=False) as labels:
            self.state, self.action = labels["state"], labels["label"]
            self.episode, self.frame = labels["episode_index"], labels["frame_index"]
            usable = labels["usable"] & (labels["split"] == 0)
        if self.horizon <= 0 or len(usable) <= self.horizon:
            raise ValueError("No complete window fits the requested horizon")
        valid = np.lib.stride_tricks.sliding_window_view(usable, self.horizon).all(axis=1)[:-1]
        valid &= self.episode[:-self.horizon] == self.episode[self.horizon:]
        valid &= self.frame[self.horizon:] == self.frame[:-self.horizon] + self.horizon
        self.starts = np.flatnonzero(valid)
        if not self.starts.size:
            raise ValueError("No complete usable training window")
        updates = max(1, len(self.instructions) * config.visits_per_epoch //
                      (windows_per_rank * world_size * grad_accumulation))
        self.batches_per_rank = updates * grad_accumulation

    def window(self, position, window_seed):
        episode, frame = int(self.episode[position]), int(self.frame[position])
        meta = self.meta[episode]
        out = {"task": self.instructions[episode], "state": torch.from_numpy(self.state[position]),
               "action": torch.from_numpy(self.action[position:position + self.horizon]),
               "window_seed": window_seed}
        for key in self.camera_keys:
            feature = "observation." + key
            prefix = "videos/" + feature
            path = self.root / self.video_path.format(video_key=feature, chunk_index=meta[prefix + "/chunk_index"],
                                                      file_index=meta[prefix + "/file_index"])
            start = meta[prefix + "/from_timestamp"] + frame / self.fps
            out[key] = rgb_window(path, start, self.horizon + 1, self.fps)
        return out

    def __iter__(self):
        worker = get_worker_info()
        offset, stride = (worker.id, worker.num_workers) if worker else (0, 1)
        for batch in range(self.skip_batches + offset, self.batches_per_rank, stride):
            for slot in range(self.windows_per_rank):
                key = f"{self.seed}/{self.epoch}/{self.rank}/{batch}/{slot}"
                draw = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
                yield self.window(self.starts[draw % len(self.starts)], draw % (2**62))
