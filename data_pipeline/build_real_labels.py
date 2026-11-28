"""DATA-01: audit the pinned real dataset and write proxy event-command labels outside Git.

Needs numpy and pyarrow (and PyAV for --images). Not used by the policy runtime.

  python -m data_pipeline.build_real_labels --dataset-root DIR --out DIR \
      [--engine-root reality-check-practice/engine] [--images]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from data_pipeline import command_labels as cl

EXPECTED_REVISION = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"
CAMERAS = ("wrist", "left", "right")
SPLIT_SALT = "rc-split-v1"
FLAG_BITS = {name: 1 << i for i, name in enumerate(cl.EXCLUDING_FLAGS)}
LINEAGE_JOINT_MATCH_RAD = 0.01
LINEAGE_MIN_OVERLAP = 60
LINEAGE_MAX_SHIFT = 80
FINGERPRINT_MIN_VALUES = 20


def load_rows(root: Path) -> dict[str, np.ndarray]:
    tables = [pq.read_table(p) for p in sorted((root / "data").glob("chunk-*/file-*.parquet"))]
    columns: dict[str, list] = {}
    for table in tables:
        for name in table.column_names:
            columns.setdefault(name, []).extend(table.column(name).to_pylist())
    rows = {k: np.asarray(v) for k, v in columns.items()}
    order = np.argsort(rows["index"], kind="stable")
    return {k: v[order] for k, v in rows.items()}


def load_json(path: Path):
    return json.loads(path.read_text())


def best_shift_error(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    best = (float("inf"), 0)
    for shift in range(-LINEAGE_MAX_SHIFT, LINEAGE_MAX_SHIFT + 1):
        x, y = (a[shift:], b) if shift >= 0 else (a, b[-shift:])
        n = min(len(x), len(y))
        if n < LINEAGE_MIN_OVERLAP:
            continue
        error = float(np.abs(x[:n, :6] - y[:n, :6]).mean())
        if error < best[0]:
            best = (error, shift)
    return best


def gripper_sequence(actions: np.ndarray) -> tuple[float, ...]:
    """Ordered gripper commands with repeats collapsed; continuous values make long sequences distinctive."""
    values = np.round(actions[:, 6], 4)
    keep = np.r_[True, values[1:] != values[:-1]]
    return tuple(values[keep].tolist())


def link_rollouts(episodes: dict[int, dict], actions: dict[int, np.ndarray]) -> dict[int, dict]:
    """Rollout -> parent human demo (any task label), by retraced joint path or identical gripper sequence."""
    demos = [e for e, m in episodes.items() if m["source_kind"] == "json"]
    sequences = {e: gripper_sequence(actions[e]) for e in episodes}
    links = {}
    for r, meta in episodes.items():
        if meta["source_kind"] != "mcap":
            continue
        scored = sorted((best_shift_error(actions[r], actions[d]), d) for d in demos)
        (error, shift), parent = scored[0]
        seq_parents = [d for d in demos
                       if len(sequences[r]) >= FINGERPRINT_MIN_VALUES and sequences[d] == sequences[r]]
        if error <= LINEAGE_JOINT_MATCH_RAD:
            link = {"parent": parent, "basis": "joint_path", "mean_abs_joint_error_rad": round(error, 5),
                    "frame_shift": shift, "runner_up_error_rad": round(scored[1][0][0], 5)}
        elif len(seq_parents) == 1:
            parent = seq_parents[0]
            final_gap = float(np.abs(actions[r][-1, :6] - actions[parent][-1, :6]).max())
            link = {"parent": parent, "basis": "gripper_command_sequence", "gripper_changes": len(sequences[r]),
                    "final_pose_max_abs_diff_rad": round(final_gap, 5), "best_joint_path_error_rad": round(error, 5)}
        else:
            link = {"parent": None, "basis": "unmatched", "best_joint_path_error_rad": round(error, 5),
                    "best_candidate": parent}
        if link["parent"] is not None:
            link["task_label_conflict"] = episodes[link["parent"]]["task_id"] != meta["task_id"]
        links[r] = link
    return links


def split_groups(episodes: dict[int, dict], links: dict[int, dict], val_fraction: float) -> dict[int, str]:
    """Whole lineage groups (demo plus its rollouts) to train/val, stratified by task, by a salted hash."""
    root = {e: (links.get(e, {}).get("parent") if links.get(e, {}).get("parent") is not None else e) for e in episodes}
    groups: dict[int, list[int]] = {}
    for e, r in root.items():
        groups.setdefault(r, []).append(e)
    split: dict[int, str] = {}
    for task in sorted({m["task_id"] for m in episodes.values()}):
        heads = [g for g in groups if episodes[g]["task_id"] == task]
        heads.sort(key=lambda g: hashlib.sha256(f"{episodes[g]['source_sha']}|{SPLIT_SALT}".encode()).hexdigest())
        n_val = max(1, round(val_fraction * len(heads))) if len(heads) >= 3 else 0
        for i, g in enumerate(heads):
            for e in groups[g]:
                split[e] = "val" if i < n_val else "train"
    return split


def speed_scaler(engine_root: Path | None):
    if engine_root is None:
        return None, None
    sys.path.insert(0, str(engine_root.resolve()))
    from rc_engine.tasks.tabletop import TabletopEnv  # noqa: PLC0415

    env = TabletopEnv("bolt_to_tray")
    env.render = False
    scaler = env._speed  # noqa: SLF001 - the engine's own SpeedScaler instance

    def scale(start, dq):
        return scaler.scale_step(np.asarray(start, dtype=float), np.asarray(dq, dtype=float))[0]

    return scale, {"engine_root": str(engine_root.resolve()), "scaler": "rc_engine.arm_limits.SpeedScaler",
                   "model_task": "bolt_to_tray"}


def audit_segments(rows: dict[str, np.ndarray], meta_eps: dict[str, np.ndarray], fps: int) -> dict:
    ep = rows["episode_index"]
    out = {"rows": int(len(ep)), "index_contiguous": bool((rows["index"] == np.arange(len(ep))).all()),
           "episodes": int(len(np.unique(ep))), "problems": []}
    max_ts_err = 0.0
    for i, e in enumerate(meta_eps["episode_index"].tolist()):
        m = np.flatnonzero(ep == e)
        if m.size == 0 or not (np.diff(m) == 1).all():
            out["problems"].append(f"episode {e}: rows not contiguous")
            continue
        if (m[0], m[-1] + 1) != (meta_eps["dataset_from_index"][i], meta_eps["dataset_to_index"][i]):
            out["problems"].append(f"episode {e}: meta row range mismatch")
        frames = rows["frame_index"][m]
        if not (frames == np.arange(m.size)).all():
            out["problems"].append(f"episode {e}: frame_index not 0..n-1")
        max_ts_err = max(max_ts_err, float(np.abs(rows["timestamp"][m] - frames / fps).max()))
        done = rows["next.done"][m]
        if not (done[-1] and not done[:-1].any()):
            out["problems"].append(f"episode {e}: next.done not only on final frame")
        for cam in CAMERAS:
            span = meta_eps[f"videos/observation.images.{cam}/to_timestamp"][i] - meta_eps[f"videos/observation.images.{cam}/from_timestamp"][i]
            if abs(span - m.size / fps) > 1e-3:
                out["problems"].append(f"episode {e}: {cam} video span {span:.3f}s != {m.size / fps:.3f}s")
    out["max_timestamp_grid_error_s"] = max_ts_err
    return out


def decode_frames(video: Path, times: list[float]) -> dict[float, np.ndarray]:
    import av  # noqa: PLC0415

    wanted, found = sorted(set(times)), {}
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        container.seek(int(max(0.0, wanted[0] - 1.0) / stream.time_base), stream=stream, backward=True)
        k = 0
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base)
            while k < len(wanted) and t >= wanted[k] - 0.5 / cl.FPS:
                found[wanted[k]] = frame.to_ndarray(format="rgb24")
                k += 1
            if k == len(wanted):
                break
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--revision", default=EXPECTED_REVISION)
    ap.add_argument("--engine-root", type=Path)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--images", action="store_true", help="decode current and derived goal views for image samples")
    ap.add_argument("--image-samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root, out = args.dataset_root, args.out
    out.mkdir(parents=True, exist_ok=True)

    info = load_json(root / "meta/info.json")
    provenance = {p["episode_index"]: p for p in load_json(root / "conversion_provenance.json")}
    annotations = {r["path"]: r for r in load_json(root / "annotations/task_classifications.json")["recordings"]}
    selection = {r["path"]: r for r in load_json(root / "curation/participant_selection.json")}
    tasks_table = pq.read_table(root / "meta/tasks.parquet").to_pydict()
    instructions = {i: t for t, i in zip(tasks_table.get("task", tasks_table.get("__index_level_0__", [])),
                                         tasks_table["task_index"])}
    meta_eps = {k: np.asarray(v) for k, v in pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pydict().items()}
    rows = load_rows(root)
    fps = int(info["fps"])
    if fps != cl.FPS:
        raise SystemExit(f"dataset fps {fps} != contract {cl.FPS}")

    state = rows["observation.state"].astype(np.float64)
    action = rows["action"].astype(np.float64)
    ep_col = rows["episode_index"]
    episode_ids = sorted(np.unique(ep_col).tolist())
    episodes: dict[int, dict] = {}
    actions: dict[int, np.ndarray] = {}
    for e in episode_ids:
        p = provenance[e]
        ann, sel = annotations[p["source_path"]], selection.get(p["source_path"], {})
        m = ep_col == e
        actions[e] = action[m]
        episodes[e] = {"episode_index": e, "original_episode_index": p.get("original_episode_index"),
                       "source_path": p["source_path"], "source_kind": p["source_kind"], "task_id": p["task_id"],
                       "source_sha": p.get("source_sha256") or ",".join(sorted(p.get("source_files_sha256", {}).values())),
                       "actor": "human_hand_guided_demo" if p["source_kind"] == "json" else "robot_rollout",
                       "object_type": sel.get("object_type"), "task_variant": sel.get("task_variant"),
                       "observed_outcome": ann.get("observed_outcome"), "outcome_basis": ann.get("annotation_basis"),
                       "frames": int(m.sum()), "instruction": instructions.get(int(rows["task_index"][m][0]))}

    segments = audit_segments(rows, meta_eps, fps)
    alignment = {}
    for e in episode_ids:
        m = np.flatnonzero(ep_col == e)
        alignment[e] = float(np.abs(action[m[:-1], :6] - state[m[1:], :6]).max()) if m.size > 1 else 0.0
    links = link_rollouts(episodes, actions)
    split = split_groups(episodes, links, args.val_fraction)
    scale, scaler_info = speed_scaler(args.engine_root)
    conflicted = {e for r, v in links.items() if v.get("task_label_conflict") for e in (r, v["parent"])}

    increments = np.zeros_like(action)
    flag_bits = np.zeros(len(action), dtype=np.int32)
    idle = np.zeros(len(action), dtype=bool)
    episode_excluded: dict[int, list[str]] = {}
    for e in episode_ids:
        m = np.flatnonzero(ep_col == e)
        meta = episodes[e]
        acts = action[m].tolist()
        inc = cl.proxy_increments(acts)
        increments[m] = inc
        flags = cl.transition_flags(acts, state[m[0]].tolist(), rows["timestamp"][m].astype(float).tolist(), scale)
        flag_bits[m] = [sum(FLAG_BITS[f] for f in fs) for fs in flags]
        previous = None
        for j, row in enumerate(inc):
            idle[m[j]] = cl.is_idle(row, previous)
            previous = row[6]
        reasons = []
        if meta["observed_outcome"] != "task_success":
            reasons.append(f"outcome {meta['observed_outcome']}")
        if float(action[m, 6].min()) > 0.5:
            reasons.append("pick task never commands the gripper closed (ambiguous demonstration)")
        if e in conflicted:
            reasons.append("task label differs between a demo and its robot replay (ambiguous task)")
        if alignment[e] > 1e-5:
            reasons.append("action is not the next measured state")
        if reasons:
            episode_excluded[e] = reasons
        meta.update({
            "split": split[e], "lineage": links.get(e, {"parent": None, "basis": "source_demo"}),
            "starts_at_home": cl.starts_at_home(state[m[0]].tolist()),
            "state0_max_dev_from_home_rad": round(float(np.abs(state[m[0], :6] - np.asarray(cl.HOME_Q)).max()), 6),
            "state0_gripper": round(float(state[m[0], 6]), 4),
            "gripper_command_min_max": [round(float(action[m, 6].min()), 4), round(float(action[m, 6].max()), 4)],
            "max_abs_proxy_increment_rad": round(float(np.abs(increments[m, :6]).max()), 5),
            "flag_counts": {f: int(sum(1 for fs in flags if f in fs)) for f in cl.EXCLUDING_FLAGS},
            "idle_rows": int(idle[m].sum()),
            "excluded_episode_reasons": reasons,
        })
    usable = (flag_bits == 0) & ~np.isin(ep_col, list(episode_excluded))
    for e in episode_ids:
        episodes[e]["usable_rows"] = int(usable[ep_col == e].sum())
    split_code = np.array([0 if split[int(e)] == "train" else 1 for e in ep_col], dtype=np.int8)

    train_rows = usable & (split_code == 0)
    stats = {"fit_on": "usable rows of train-split episodes",
             "rows": int(train_rows.sum()),
             "increment_mean": increments[train_rows, :6].mean(0).round(6).tolist(),
             "increment_std": increments[train_rows, :6].std(0).round(6).tolist(),
             "state_mean": state[train_rows].mean(0).round(6).tolist(),
             "state_std": state[train_rows].std(0).round(6).tolist(),
             "gripper_target_mean": round(float(action[train_rows, 6].mean()), 6)}

    np.savez_compressed(out / "labels.npz", episode_index=ep_col, frame_index=rows["frame_index"],
                        timestamp=rows["timestamp"], state=state.astype(np.float32),
                        velocity=rows["observation.velocity"].astype(np.float32), action_abs=action.astype(np.float32),
                        label=increments.astype(np.float32), usable=usable, flag_bits=flag_bits, idle=idle,
                        split=split_code)

    # Small batch: chunk starts from usable train rows, every window fully usable.
    rng = np.random.default_rng(args.seed)
    candidates = []
    for e in episode_ids:
        if split[e] != "train" or e in episode_excluded:
            continue
        m = np.flatnonzero(ep_col == e)
        candidates += [(e, int(m[t])) for t in cl.chunk_starts(usable[m].tolist(), args.horizon)]
    pick = sorted(rng.choice(len(candidates), size=min(args.batch_size, len(candidates)), replace=False).tolist())
    chosen = [candidates[i] for i in pick]
    H = args.horizon
    chunk = np.zeros((len(chosen), H, 7), dtype=np.float32)
    mask = np.zeros((len(chosen), H), dtype=bool)
    for b, (e, r) in enumerate(chosen):
        last = int(np.flatnonzero(ep_col == e)[-1])
        n = min(H, last - r + 1)
        chunk[b, :n], mask[b, :n] = increments[r:r + n], True
        chunk[b, n:, 6] = increments[r + n - 1, 6]
    batch = {"episode_index": np.array([e for e, _ in chosen]), "frame_index": rows["frame_index"][[r for _, r in chosen]],
             "state": state[[r for _, r in chosen]].astype(np.float32),
             "label_chunk": chunk, "label_mask": mask,
             "task_index": rows["task_index"][[r for _, r in chosen]]}
    np.savez_compressed(out / "training_batch.npz", **batch)

    image_samples = []
    if args.images:
        image_dir = out / "batch_images"
        image_dir.mkdir(exist_ok=True)
        from PIL import Image  # noqa: PLC0415

        meta_index = {int(e): i for i, e in enumerate(meta_eps["episode_index"].tolist())}
        local = []
        for e, r in chosen:
            i = meta_index[e]
            files = [root / f"videos/observation.images.{c}/chunk-{int(meta_eps[f'videos/observation.images.{c}/chunk_index'][i]):03d}/"
                     f"file-{int(meta_eps[f'videos/observation.images.{c}/file_index'][i]):03d}.mp4" for c in CAMERAS]
            if all(f.exists() for f in files):
                local.append((e, r, i, files))
        for e, r, i, files in local[:args.image_samples]:
            frame = int(rows["frame_index"][r])
            sample = {"episode_index": e, "frame_index": frame, "row": r, "task_id": episodes[e]["task_id"],
                      "instruction": episodes[e]["instruction"], "camera_order": list(CAMERAS),
                      "goal_provenance": "final retained frame of the same episode; outcome label is a sampled-visual "
                                         "'task_success', not an environment predicate",
                      "images": {}, "goal": {}}
            for cam, video in zip(CAMERAS, files):
                start = float(meta_eps[f"videos/observation.images.{cam}/from_timestamp"][i])
                t_now, t_goal = start + frame / fps, start + (episodes[e]["frames"] - 1) / fps
                decoded = decode_frames(video, [t_now, t_goal])
                for key, t in (("images", t_now), ("goal", t_goal)):
                    path = image_dir / f"ep{e:02d}_f{frame:03d}_{key}_{cam}.jpg"
                    Image.fromarray(decoded[t]).save(path, quality=90)
                    sample[key][cam] = path.name
                    if decoded[t].shape != (360, 640, 3):
                        raise SystemExit(f"unexpected frame shape {decoded[t].shape}")
            sample["state"] = state[r].round(6).tolist()
            sample["label_chunk"] = increments[r:r + H].round(6).tolist()
            image_samples.append(sample)
        (out / "batch_images.json").write_text(json.dumps(image_samples, indent=1) + "\n")

    report = {
        "contract": cl.CONTRACT_ID,
        "dataset": {"repo": "w3joe/reality-check-dataset", "requested": "v3.0", "resolved_revision": args.revision,
                    "codebase_version": info.get("codebase_version"), "fps": fps,
                    "episodes": len(episode_ids), "rows": int(len(ep_col)), "features": sorted(info["features"]),
                    "goal_features": sorted(k for k in info["features"] if "goal" in k)},
        "segments": segments,
        "alignment": {"max_abs_action_minus_next_state_rad": max(alignment.values()),
                      "meaning": "action[t,:6] == state[t+1,:6]: absolute next achieved pose, not a controller target"},
        "lineage": {"rollouts": len(links), "linked_joint_path": sum(1 for v in links.values() if v["basis"] == "joint_path"),
                    "linked_gripper_sequence": sum(1 for v in links.values() if v["basis"] == "gripper_command_sequence"),
                    "task_label_conflicts": sorted([r, v["parent"]] for r, v in links.items() if v.get("task_label_conflict")),
                    "unmatched": sorted(r for r, v in links.items() if v["parent"] is None)},
        "speed_check": scaler_info or "not run (no --engine-root): speed_scaled flags are absent",
        "rows": {"total": int(len(ep_col)), "usable": int(usable.sum()), "idle": int(idle.sum()),
                 "flag_counts": {f: int(((flag_bits & bit) != 0).sum()) for f, bit in FLAG_BITS.items()},
                 "rows_with_any_flag": int((flag_bits != 0).sum()),
                 "episodes_with_any_flag": int(len(np.unique(ep_col[flag_bits != 0])))},
        "excluded_episodes": {str(k): v for k, v in episode_excluded.items()},
        "off_home_episodes": [e for e in episode_ids if not episodes[e]["starts_at_home"]],
        "splits": {"method": f"lineage groups (demo + linked rollouts), stratified by task, sha256(source|{SPLIT_SALT})",
                   "train": [e for e in episode_ids if split[e] == "train"],
                   "val": [e for e in episode_ids if split[e] == "val"],
                   "usable_rows": {"train": int(train_rows.sum()), "val": int((usable & (split_code == 1)).sum())}},
        "normalization": stats,
        "batch": {"samples": len(chosen), "horizon": H, "image_samples": len(image_samples),
                  "chunk_start_rule": "every in-episode row of the window usable; rows past episode end masked"},
        "flag_bits": FLAG_BITS,
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "episode_manifest.json").write_text(json.dumps([episodes[e] for e in episode_ids], indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("rows", "lineage", "excluded_episodes", "off_home_episodes")}, indent=1))
    print("usable rows train/val:", report["splits"]["usable_rows"], "batch:", report["batch"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
