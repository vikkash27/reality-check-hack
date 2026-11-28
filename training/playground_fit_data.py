"""Prepare the bounded three-camera FLUX fit. Generate real and sim parts independently."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from data_pipeline.command_labels import CONTRACT_ID, JOINT_STEP_LIMIT
from training.flux_pilot_step import CAMERAS
from training.modal_pilot import PINNED_DATASET_SHA, PINNED_DATASET_REPO

HORIZON = 16


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame_array(image):
    import numpy as np
    from PIL import Image
    return np.asarray(image.convert("RGB").resize((192, 108), Image.Resampling.BILINEAR)).transpose(2, 0, 1)


def pick_starts(usable, count):
    """Select evenly spaced contiguous eligible chunks, leaving a final observation."""
    import numpy as np
    if len(usable) <= HORIZON:
        return []
    mask = np.lib.stride_tricks.sliding_window_view(usable, HORIZON).all(axis=1)[:-1]
    valid = np.flatnonzero(mask)
    if not len(valid):
        return []
    picks = np.linspace(0, len(valid) - 1, num=min(count, len(valid))).round().astype(int)
    return valid[picks].tolist()


def write_window(directory, meta, images, state, actions, *, image_count=HORIZON+1):
    import numpy as np
    state = np.asarray(state, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    if (state.shape != (7,) or actions.shape != (HORIZON, 7)
            or not np.isfinite(state).all() or not np.isfinite(actions).all()
            or np.abs(actions[:, :6]).max() > JOINT_STEP_LIMIT + 1e-6
            or actions[:, 6].min() < 0 or actions[:, 6].max() > 1):
        raise ValueError(f"Invalid state/action at {meta}")
    if set(images) != set(CAMERAS) or any(view.shape != (image_count, 3, 108, 192)
                                         or view.dtype != np.uint8 for view in images.values()):
        raise ValueError("Expected a synchronized three-view RGB sequence")
    name = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:24] + ".npz"
    path = directory / name
    if path.exists():
        raise ValueError("Repeated window identity")
    np.savez_compressed(path, state=state, action=actions, **images)
    return {**meta, "file": name, "sha256": sha256(path)}


def _video_frames(path, start, length, fps):
    import av
    import numpy as np
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            index = round(frame.pts * stream.time_base * fps)
            if index < round(start * fps):
                continue
            if index != round(start * fps) + len(frames):
                raise ValueError(f"Discontinuous video in {path}")
            frames.append(frame_array(frame.to_image()))
            if len(frames) == length:
                return np.stack(frames)
    raise ValueError(f"Incomplete window in {path}")


def real_windows(root, audit, output, *, plan=None):
    import numpy as np
    import pyarrow.parquet as pq
    from collections import Counter
    report = json.loads((audit / "audit_report.json").read_text())
    dataset = report["dataset"]
    if ((dataset["repo"], dataset["resolved_revision"], dataset["fps"]) !=
            (PINNED_DATASET_REPO, PINNED_DATASET_SHA, 20) or report["contract"] != CONTRACT_ID
            or not report["speed_check"]):
        raise ValueError("Expected the speed-audited pinned real dataset")
    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != 20:
        raise ValueError("Expected 20 Hz camera streams")
    video_meta = {x["episode_index"]: x for x in pq.read_table(root / "meta/episodes").to_pylist()}
    episodes = json.loads((audit / "episode_manifest.json").read_text())
    windows, selected = [], Counter()
    with np.load(audit / "labels.npz", allow_pickle=False) as labels:
        state, action = labels["state"], labels["label"]
        ep_index, f_index = labels["episode_index"], labels["frame_index"]
        split_code, usable = labels["split"], labels["usable"]
        for ep in sorted(episodes, key=lambda x: x["source_sha"]):
            if (ep["lineage"]["basis"] != "source_demo" or ep["observed_outcome"] != "task_success"
                    or ep["excluded_episode_reasons"]):
                continue
            train = ep["split"] == "train"
            split = {"train": "train", "val": "validation"}[ep["split"]]
            key = ep["task_id"], split
            idx = ep["episode_index"]
            n_starts, image_count = (4 if train else 3), HORIZON+1
            if plan is not None:
                if idx not in plan:
                    continue
                split, n_starts = plan[idx]
                image_count = 1
            elif selected[key] >= (3 if train else 2):
                continue
            rows = np.flatnonzero(ep_index == idx)
            if not np.array_equal(f_index[rows], np.arange(ep["frames"])) or not (split_code[rows] == int(not train)).all():
                raise ValueError(f"Real metadata and labels disagree for {idx}")
            starts = pick_starts(usable[rows], n_starts)
            if starts:
                selected[key] += 1
            for frame in starts:
                meta = dict(source="real_proxy", parent=f"real:{idx}", episode=idx, frame=frame, split=split,
                            instruction=ep["instruction"], task=ep["task_id"], variant="human_demo",
                            source_sha=ep["source_sha"], source_path=ep["source_path"])
                images = {}
                for key in CAMERAS:
                    feature = "observation." + key
                    table = video_meta[idx]
                    prefix = "videos/" + feature
                    path = root / info["video_path"].format(video_key=feature, chunk_index=table[prefix+"/chunk_index"],
                                                          file_index=table[prefix+"/file_index"])
                    start = table[prefix+"/from_timestamp"] + frame / 20
                    images[key] = _video_frames(path, start, image_count, 20)
                windows.append(write_window(output, meta, images, state[rows[frame]], action[rows[frame:frame+HORIZON]],
                                            image_count=image_count))
    return windows, {"dataset": dataset, "audits": {name: sha256(audit / name) for name in
                      ("labels.npz", "episode_manifest.json", "audit_report.json")}}


def sim_windows(roots, output, *, selection=None):
    import numpy as np
    from PIL import Image
    windows, episodes = [], {}
    for path in sorted(p for root in roots for p in root.glob("*/episode.json")):
        ep = json.loads(path.read_text())
        if not (ep["outcome"]["success"] is True and ep["reproduced"] is True
                and ep["replay"]["success"] is True and ep["replay"]["hashes_match"] is True):
            continue
        split, n_starts, image_count = ep["split"], 6, HORIZON+1
        if selection is not None:
            chosen = selection(ep)
            if chosen is None:
                continue
            split, n_starts = chosen
            image_count = 1
        directory = path.parent
        rows = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
        if [r["step"] for r in rows] != list(range(len(rows))):
            raise ValueError(f"Discontinuous episode {directory}")
        valid = [r["imitation_ok"] is True and r["injected"] is False and r["segment"] in ("clean", "recovery")
                 for r in rows]
        episode_sha = sha256(path)
        episodes[episode_sha] = {"name": directory.name, "steps_sha256": sha256(directory / "steps.jsonl"),
                                 "generator_sha256": ep["generator_sha256"], "score": ep["outcome"]["score"]}
        for frame in pick_starts(valid, n_starts):
            images = {}
            for key in CAMERAS:
                camera = key.split(".")[-1]
                frames = []
                for i in range(frame, frame + image_count):
                    with Image.open(directory / "images" / camera / f"{i:04d}.jpg") as image:
                        frames.append(frame_array(image))
                images[key] = np.stack(frames)
            row = rows[frame]
            meta = dict(source="sim_applied", parent="sim:" + ep["parent_id"], seed=ep["seed"], frame=frame,
                        split=split, task=ep["task_id"], instruction=ep["instruction"], variant=ep["variant"],
                        segment=row["segment"], episode_sha256=episode_sha)
            state = [*row["proprio"]["joint_pos"], row["proprio"]["gripper"]]
            actions = [r["action"] for r in rows[frame:frame+HORIZON]]
            windows.append(write_window(output, meta, images, state, actions, image_count=image_count))
    return windows, {"episodes": episodes}


def check_groups(windows):
    groups = {}
    for w in windows:
        split = w["split"]
        if split not in ("train", "validation") or groups.setdefault(w["parent"], split) != split:
            raise ValueError(f"Unexpected or leaked parent split for {w['parent']}")
    if set(groups.values()) != {"train", "validation"}:
        raise ValueError("Expected independent training and validation groups")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-root", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--sim-root", type=Path, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.sim_root) == bool(args.real_root) or (args.real_root and not args.audit):
        parser.error("Choose --real-root with --audit or one or more --sim-root")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "inputs"
        stage.mkdir()
        windows, provenance = (real_windows(args.real_root, args.audit, stage) if args.real_root
                               else sim_windows(args.sim_root, stage))
        check_groups(windows)
        (stage / "manifest.json").write_text(json.dumps({"windows": windows, "source": provenance}, indent=2))
        stage.rename(args.out)
    print(f"{len(windows)} windows under {args.out}")
