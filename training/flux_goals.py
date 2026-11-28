"""Build and read local six-view, 16-step FLUX windows from replayed simulator successes.

  python -m training.flux_goals build --source .local/playground/data-v1 \
      --source .local/playground/nut-training-v1 --output .local/playground/flux-goals-v1
  PYTHONPATH=.:/path/to/flux-action/src python -m training.flux_goals smoke \
      --dataset .local/playground/flux-goals-v1 --fit-report /path/to/fit/report.json

GoalWindows(root, split)[i] returns a single native training batch. Current
frames t..t+16 and goal frames share camera order. A target row at t is the
applied change to the commanded joints plus absolute gripper opening.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import tempfile

from training.flux_pilot_step import CAMERAS, UPSTREAM_REVISION
from training.playground_fit_data import HORIZON, frame_array, sha256

ROLES = ("wrist", "left", "right")
GOALS = tuple("images.goal_" + role for role in ROLES)
STREAMS = CAMERAS + GOALS
# Keep the earlier 80 x 96 pixels per camera cell, now in a 2 x 3 grid.
CANVAS = (160, 288)
TASKS = {"bolt_to_tray", "lab_nut_alignment"}


def eligible_starts(mask):
    import numpy as np
    if len(mask) < HORIZON:
        return []
    return np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask, HORIZON).all(axis=1)).tolist()


def image_array(path, digest):
    from PIL import Image
    raw = path.read_bytes()
    digest.update(hashlib.sha256(raw).digest())
    with Image.open(io.BytesIO(raw)) as im:
        if im.size != (640, 360) or im.mode != "RGB" or im.format != "JPEG":
            raise ValueError(f"Expected a 640x360 RGB wire JPEG: {path}")
        return frame_array(im)


def convert(source, stage, ep, identity):
    import numpy as np
    rows = [json.loads(s) for s in (source / "steps.jsonl").read_text().splitlines()]
    size = len(rows)
    if (size != ep["replay"]["steps"] or [r["step"] for r in rows] != list(range(size))
            or any(r["applied"] != 1 for r in rows)):
        raise ValueError(f"State/action alignment mismatch: {source}")
    mask = np.array([r["imitation_ok"] is True and r["injected"] is False
                     and r["segment"] in {"clean", "recovery"} for r in rows], dtype=bool)
    starts = eligible_starts(mask)
    if not starts:
        return None
    action = np.asarray([r["action"] for r in rows], dtype=np.float32)
    state = np.asarray([[*r["proprio"]["joint_pos"], r["proprio"]["gripper"]] for r in rows], dtype=np.float32)
    if (action.shape != (size, 7) or state.shape != (size, 7) or not np.isfinite(action).all()
            or not np.isfinite(state).all() or np.abs(action[:, :6]).max() > .050001
            or np.any((action[:, 6] < 0) | (action[:, 6] > 1))):
        raise ValueError(f"Invalid seven-channel action/state in {source}")
    directory = stage / identity
    directory.mkdir()
    np.savez(directory / "labels.npz", action=action, state=state, eligible=mask)
    current_sha, goal_sha = {}, {}
    for key, goal, role in zip(CAMERAS, GOALS, ROLES, strict=True):
        goal_path = source / "goal" / f"{role}.jpg"
        goal_sha[role] = sha256(goal_path)
        np.save(directory / (goal + ".npy"), image_array(goal_path, hashlib.sha256()))
        sequence = np.lib.format.open_memmap(directory / (key + ".npy"), mode="w+", dtype=np.uint8,
                                             shape=(size + 1, 3, 108, 192))
        digest = hashlib.sha256()
        for i in range(size + 1):
            sequence[i] = image_array(source / "images" / role / f"{i:04d}.jpg", digest)
        sequence.flush()
        del sequence
        current_sha[role] = digest.hexdigest()
    return {**{k: ep[k] for k in ("parent_id", "task_id", "variant", "instruction", "seed", "split")},
            "directory": identity, "starts": starts, "eligible_actions": int(mask.sum()), "steps": size,
            "segment_windows": dict(Counter(rows[t]["segment"] for t in starts)), "score": ep["outcome"]["score"],
            "source_episode_sha256": sha256(source / "episode.json"), "journal_sha256": sha256(source / "steps.jsonl"),
            "current_jpeg_sequence_sha256": current_sha, "goal_jpeg_sha256": goal_sha}


def build(roots, output):
    if output.exists():
        raise FileExistsError(output)
    if any(not root.is_dir() or not any(root.glob("*/episode.json")) for root in roots):
        raise ValueError("Each source must contain raw simulator episode directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    episodes, splits, goals, identities = [], {}, {}, set()
    exclusions = Counter()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        for path in sorted(p for root in roots for p in root.glob("*/episode.json")):
            ep = json.loads(path.read_text())
            if ep["task_id"] not in TASKS:
                exclusions["unsupported_task"] += 1
                continue
            if ep["seed"] < 10000 or 30000 <= ep["seed"] < 40000:
                exclusions["outside_development_seed_range"] += 1
                continue
            parent = ep["parent_id"]
            if parent != f"{ep['task_id']}:{ep['seed']}" or not ep["instruction"].strip():
                raise ValueError(f"Invalid task/seed/instruction lineage: {path}")
            if ep["split"] not in {"train", "validation"} or splits.setdefault(parent, ep["split"]) != ep["split"]:
                raise ValueError(f"Parent split conflict: {parent}")
            if not (ep["outcome"]["success"] is True and ep["reproduced"] is True
                    and ep["replay"]["success"] is True and ep["replay"]["hashes_match"] is True):
                exclusions["unsuccessful_or_unverified"] += 1
                continue
            uid = (parent, ep["variant"])
            if uid in identities:
                raise ValueError(f"Duplicate episode: {uid}")
            identities.add(uid)
            name = hashlib.sha256(json.dumps(uid, separators=(",", ":")).encode()).hexdigest()[:20]
            meta = convert(path.parent, stage, ep, name)
            if meta is None:
                exclusions["no_wholly_eligible_chunk"] += 1
                continue
            if goals.setdefault(parent, meta["goal_jpeg_sha256"]) != meta["goal_jpeg_sha256"]:
                raise ValueError(f"Goal views changed across matched variants for {parent}")
            episodes.append(meta)
        if not episodes:
            raise ValueError("No replayed eligible task episodes found")
        manifest = {"schema_version": 1, "upstream": UPSTREAM_REVISION, "camera_order": STREAMS, "canvas_hw": CANVAS,
                    "horizon": HORIZON, "real_episodes": 0, "excluded": exclusions, "episodes": episodes}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)


class GoalWindows:
    """Read-only map of eligible windows for one split, materialized on CPU as native B=1 batches."""

    def __init__(self, root, split):
        if split not in {"train", "validation"}:
            raise ValueError(split)
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        if manifest["schema_version"] != 1 or tuple(manifest["camera_order"]) != STREAMS or manifest["horizon"] != HORIZON:
            raise ValueError("Incompatible goal-window schema")
        self.windows = [(ep, t) for ep in manifest["episodes"] if ep["split"] == split for t in ep["starts"]]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        import numpy as np
        import torch
        ep, t = self.windows[index]
        folder = self.root / ep["directory"]
        end = t + HORIZON
        with np.load(folder / "labels.npz", allow_pickle=False) as data:
            mask = data["eligible"][t:end]
            if len(mask) != HORIZON or not mask.all():
                raise ValueError("Manifest points to an ineligible chunk")
            state = torch.from_numpy(data["state"][t]).view(1, 1, 7)
            action = torch.from_numpy(data["action"][t:end])[None]
        seed = int(hashlib.sha256(f"{ep['directory']}:{t}".encode()).hexdigest()[:15], 16)
        batch = {"task": [ep["instruction"]], "state": state, "command_history": state,
                 "action": action, "window_seed": torch.tensor([seed]), "eligible": torch.from_numpy(mask)[None]}
        for current, goal in zip(CAMERAS, GOALS, strict=True):
            frames = np.load(folder / (current + ".npy"), mmap_mode="r", allow_pickle=False)
            batch[current] = torch.from_numpy(frames[t:end+1].copy())[None]
            target = torch.from_numpy(np.load(folder / (goal + ".npy"), allow_pickle=False))
            batch[goal] = target[None, None].expand(1, HORIZON+1, -1, -1, -1)
        return batch


def configure(recipe):
    """Construct native config for six views from an existing FLUX fit config."""
    from flux_action.config import PolicyConfig
    config = PolicyConfig(**{**recipe, "camera_layout": "grid", "camera_keys": STREAMS, "canvas_hw": CANVAS})
    if config.chunk_size != HORIZON or config.action_dim != 7:
        raise ValueError("Expected the 16-step UR12e fit recipe")
    config.validate_training()
    config.validate_inference()
    return config


def smoke(root, report):
    import torch
    from flux_action.processing.packing import materialize_video
    fit = json.loads(report.read_text())
    if fit["upstream"] != UPSTREAM_REVISION:
        raise ValueError("Training report uses a different upstream source revision")
    config = configure(fit["config"])
    results = []
    for split in ("train", "validation"):
        dataset = GoalWindows(root, split)
        sampled = set()
        for i, (ep, _) in enumerate(dataset.windows):
            group = (ep["task_id"], ep["segment_windows"].get("recovery", 0) > 0)
            if group in sampled:
                continue
            sampled.add(group)
            batch = dataset[i]
            cameras = torch.stack([batch[k][0] for k in config.camera_order])
            video = materialize_video(cameras, None, "cpu", layout=config.camera_layout, canvas_hw=config.canvas_hw)
            changed = cameras.clone()
            changed[3:] = 0
            alternate = materialize_video(changed, None, "cpu", layout=config.camera_layout, canvas_hw=config.canvas_hw)
            mid = CANVAS[0] // 2
            if (video.shape != (3, HORIZON+1, *CANVAS) or not torch.isfinite(video).all()
                    or not torch.equal(alternate[:, :, :mid], video[:, :, :mid])
                    or torch.equal(alternate[:, :, mid:], video[:, :, mid:])
                    or not all(torch.equal(batch[k][:, :1].expand_as(batch[k]), batch[k]) for k in GOALS)):
                raise ValueError("Six-view packing or temporal constancy check failed")
            results.append({"split": split, "task": group[0], "recovery": group[1], "parent": ep["parent_id"],
                            "variant": ep["variant"], "native_video_shape": list(video.shape),
                            "stream_shape": list(batch[CAMERAS[0]].shape), "state_shape": list(batch["state"].shape),
                            "action_shape": list(batch["action"].shape), "mask_shape": list(batch["eligible"].shape),
                            "zeroing_goals_changed_only_bottom_grid_row": True})
    manifest = json.loads((root / "manifest.json").read_text())
    counts = Counter()
    parents = {}
    for ep in manifest["episodes"]:
        for seg, num in ep["segment_windows"].items():
            key = f"{ep['split']}/{ep['task_id']}/{seg}"
            counts[key] += num
            parents.setdefault(key, set()).add(ep["parent_id"])
    return {"manifest_sha256": sha256(root / "manifest.json"), "upstream_source": UPSTREAM_REVISION, "fit_config_report_sha256": sha256(report),
            "torch_cpu": str(torch.__version__), "windows": counts, "parents": {k: sorted(v) for k, v in parents.items()},
            "excluded_episodes": manifest["excluded"], "real_episodes": 0, "samples": results,
            "camera_order": STREAMS, "canvas_hw": CANVAS, "scope": "CPU native upstream preprocessing only"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build")
    create.add_argument("--source", type=Path, action="append", required=True)
    create.add_argument("--output", type=Path, required=True)
    inspect = commands.add_parser("smoke")
    inspect.add_argument("--dataset", type=Path, required=True)
    inspect.add_argument("--fit-report", type=Path, required=True)
    inspect.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.source, args.output)
    else:
        answer = json.dumps(smoke(args.dataset, args.fit_report), indent=2) + "\n"
        if args.report:
            args.report.write_text(answer)
        print(answer)
