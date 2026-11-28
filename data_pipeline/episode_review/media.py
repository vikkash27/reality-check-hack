"""Render one source-bound six-view practice MP4 per unique admitted native episode."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data_pipeline.episode_review.native import _read
from data_pipeline.episode_review.store import read, write
from training.flux_goals import ROLES
from training.playground_fit_data import HORIZON, frame_array, sha256

WIDTH, HEIGHT = 960, 468


def _font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _probe(path, steps, fps):
    result = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    [stream] = json.loads(result)["streams"]
    if (
        stream["codec_name"] != "h264"
        or (stream["width"], stream["height"]) != (WIDTH, HEIGHT)
        or stream["r_frame_rate"] != f"{fps}/1"
        or int(stream["nb_frames"]) != steps
        or abs(float(stream["duration"]) - steps / fps) > 0.0001
    ):
        raise ValueError(f"Unexpected MP4 timing or dimensions for {path}")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return stream


def _render(row, root, out, review_hash, replay_media=None):
    ref, cameras = row["source"], row["cameras"]
    shard = _read(root, ref["shard"])
    folder = _read(shard, ref["episode"]).parent
    if (
        sha256(folder / "episode.json") != ref["episode_sha256"]
        or sha256(_read(shard, ref["trajectory"])) != ref["trajectory_sha256"]
        or sha256(_read(shard, ref["manifest"])) != ref["manifest_sha256"]
    ):
        raise ValueError("Native producer artifact has changed")
    if (
        read(folder / "episode.json")["parent"] != row["parent"]
        or folder.name != row["parent"]
    ):
        raise ValueError("Episode locator mismatch")
    name = f"{row['parent']}-{row['episode_hash'][:12]}"
    video, metadata = out / (name + ".mp4"), out / (name + ".json")
    steps = ref["steps"]
    windows = {w["frame"]: w for w in ref["windows"]}
    image_root = shard
    replay_audit = None
    if replay_media:
        if row["gate"] != "critic_recovery" or row["split"] != "train" or windows:
            raise ValueError(
                "Only replay-verified development failures can use separate media"
            )
        audit_ref = replay_media["attestation"]
        audit_path = Path(audit_ref["file"])
        if sha256(audit_path) != audit_ref["sha256"]:
            raise ValueError("Changed replay attestation")
        replay_audit = read(audit_path)
        if (
            any(
                replay_audit[k] != row[k]
                for k in ("episode_hash", "action_hash", "reset_hash")
            )
            or replay_audit["trajectory_sha256"] != ref["trajectory_sha256"]
        ):
            raise ValueError(
                "Replay attestation belongs to a different recorded episode"
            )
        fps, frames, reset = (
            replay_audit["fps"],
            replay_media["frames"],
            replay_media["reset_views"],
        )
        if (
            sorted({int(k) for k in replay_audit["frame_sha256"]}) != frames
            or not frames
            or frames[0] != 0
            or fps != 20
            or frames[-1] >= steps
            or replay_audit["goal_sha256"] != reset["goals"]
            or reset["instruction"] != row["instruction"]
        ):
            raise ValueError("Replay sampling or goal binding mismatch")
        folder = Path(replay_media["folder"]).resolve(strict=True)
        image_root = folder
    else:
        fps = cameras["fps"]
        frames = sorted({0, *windows})
        if (
            not windows
            or cameras["frames"] != sorted(windows)
            or cameras["order"] != list(ROLES)
        ):
            raise ValueError("Missing aligned source windows")
        reset = cameras["reset_views"]
    if video.is_file() and metadata.is_file():
        info = read(metadata)
        if (
            info["clip"]["sha256"] != sha256(video)
            or info["review_manifest_sha256"] != review_hash
            or info["clip"]["action_hash"] != row["action_hash"]
            or info.get("replay_media") != replay_media
        ):
            raise ValueError(f"Changed input or MP4 for {name}")
        return info["clip"]
    instruction = row["instruction"]
    template = Image.new("RGB", (WIDTH, HEIGHT), "#10171d")
    draw = ImageDraw.Draw(template)
    body, small = _font(19), _font(15)
    draw.text((10, 6), instruction, font=body, fill="white")
    goals, goals_ref = {}, {}
    for j, role in enumerate(ROLES):
        draw.text(
            (320 * j + 10, 37), f"CURRENT   {role.upper()}", font=small, fill="#c5e2ff"
        )
        draw.text(
            (320 * j + 10, 244), f"GOAL   {role.upper()}", font=small, fill="#c5e2ff"
        )
        goal = _read(folder, f"goal-{role}.jpg")
        if sha256(goal) != reset["goals"][role]:
            raise ValueError("Changed goal image")
        with Image.open(goal) as image:
            goals[role] = frame_array(image)[None]
            template.paste(image.convert("RGB").resize((320, 180)), (320 * j, 267))
        goals_ref[role] = {
            "file": str(goal.relative_to(image_root)),
            "sha256": sha256(goal),
        }
    mappings = []
    with TemporaryDirectory(dir=out) as temporary:
        stage = Path(temporary)
        timeline = ["ffconcat version 1.0"]
        with np.load(_read(shard, ref["trajectory"]), allow_pickle=False) as trajectory:
            actions, state = trajectory["action"], trajectory["state"]
            if (
                hashlib.sha256(actions.astype("<f8").tobytes()).hexdigest()
                != row["action_hash"]
            ):
                raise ValueError(
                    "Applied action identity differs from the native recording"
                )
        for idx, (frame, stop) in enumerate(
            zip(frames, [*frames[1:], steps], strict=True)
        ):
            if stop <= frame:
                raise ValueError("Nonmonotonic native frames")
            tile = template.copy()
            frame_refs = {}
            window = windows.get(frame)
            labels = {}
            if window:
                window_path = _read(shard, window["file"])
                if sha256(window_path) != window["sha256"]:
                    raise ValueError("Changed learner window")
                with np.load(window_path, allow_pickle=False) as arrays:
                    if not np.array_equal(
                        arrays["state"], state[frame].astype("f4")
                    ) or not np.array_equal(
                        arrays["action"], actions[frame : frame + HORIZON].astype("f4")
                    ):
                        raise ValueError("Changed state/action alignment")
                    labels = {
                        key: arrays[key] for key in arrays if key.startswith("images.")
                    }
            for j, role in enumerate(ROLES):
                path = _read(folder, f"{frame}-{role}.jpg")
                identity = sha256(path)
                if (
                    replay_audit
                    and replay_audit["frame_sha256"][str(frame)][role] != identity
                ):
                    raise ValueError("Frame differs from the native replay attestation")
                if frame == 0 and identity != reset["current"][role]:
                    raise ValueError("Reset image mismatch")
                with Image.open(path) as image:
                    if window and (
                        not np.array_equal(
                            labels["images." + role], frame_array(image)[None]
                        )
                        or not np.array_equal(
                            labels["images.goal_" + role], goals[role]
                        )
                    ):
                        raise ValueError("Camera alignment mismatch")
                    tile.paste(image.convert("RGB").resize((320, 180)), (320 * j, 59))
                frame_refs[role] = {
                    "file": str(path.relative_to(image_root)),
                    "sha256": identity,
                }
            ImageDraw.Draw(tile).text(
                (10, 448),
                f"Source frame {frame}  |  {frame / fps:.2f} s  |  Held until {stop / fps:.2f} s",
                font=small,
                fill="white",
            )
            filename = f"frame-{idx:05}.jpg"
            tile.save(stage / filename, quality=90)
            timeline.extend(
                (
                    f"file '{filename}'",
                    f"option framerate {fps}",
                    f"duration {(stop - frame) / fps:.6f}",
                )
            )
            mappings.append(
                {
                    "source_frame": frame,
                    "video_start_frame": frame,
                    "video_stop_frame_exclusive": stop,
                    "source_time_from_reset_s": frame / fps,
                    "current": frame_refs,
                    "window": window,
                }
            )
        timeline.extend((f"file '{filename}'", f"option framerate {fps}"))
        (stage / "timeline.txt").write_text("\n".join(timeline) + "\n")
        temporary_video = stage / "result.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-threads",
                "1",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(stage / "timeline.txt"),
                "-filter_threads",
                "1",
                "-vf",
                f"fps={fps}",
                "-frames:v",
                str(steps),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temporary_video),
            ],
            check=True,
        )
        stream = _probe(temporary_video, steps, fps)
        clip = {
            "file": video.name,
            "path": str(video),
            "sha256": sha256(temporary_video),
            "metadata": str(metadata),
            "episode_hash": row["episode_hash"],
            "action_hash": row["action_hash"],
            "parent": row["parent"],
            "family": row["family"],
            "source_role": row["source_role"],
            "split": row["split"],
            "gate": row["gate"],
            "frame_count": steps,
            "fps": fps,
            "duration_s": steps / fps,
        }
        info = {
            "clip": clip,
            "source": {k: v for k, v in ref.items() if k != "windows"},
            "source_root": str(root),
            "review_manifest_sha256": review_hash,
            "replay_media": replay_media,
            "image_root": str(image_root),
            "source_privilege": row["source_privilege"],
            "instruction": instruction,
            "camera_order": list(ROLES),
            "goals": goals_ref,
            "mapping": mappings,
            "stream": stream,
            "sampling": "Replay samples held until the next captured sample or the episode boundary; simulator-relative times.",
        }
        os.replace(temporary_video, video)
        write(metadata, info)
        return clip


def render(manifest, out, workers=3, exclude=()):
    out.mkdir(parents=True, exist_ok=True)
    review_hash = sha256(manifest)
    doc = read(manifest)
    root = Path(doc["sources"]["native_root"]).resolve(strict=True)
    rows = [
        r
        for r in doc["episodes"]
        if r["gate"] == "imitation"
        and r["split"] == "train"
        and r.get("source_role") == "teacher"
        and r.get("source", {}).get("windows")
    ]
    if not rows or len({r["episode_hash"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct admitted practice episodes")
    prior = [clip for path in exclude for clip in read(path)["clips"]]
    episode_ids = {clip["episode_hash"] for clip in prior}
    action_ids = {clip["action_hash"] for clip in prior}
    media_ids = {clip["sha256"] for clip in prior}
    unique = []
    for row in rows:
        if row["episode_hash"] in episode_ids or row["action_hash"] in action_ids:
            continue
        episode_ids.add(row["episode_hash"])
        action_ids.add(row["action_hash"])
        unique.append(row)
    rows = unique
    # Start with a different family in each worker so early results cover varied tasks.
    groups = [
        list(g)
        for _, g in itertools.groupby(
            sorted(rows, key=lambda r: r["family"]), key=lambda r: r["family"]
        )
    ]
    rows = [
        r for batch in itertools.zip_longest(*groups) for r in batch if r is not None
    ]
    index = out / "inventory.json"
    old = read(index) if index.exists() else {}
    excluded_hashes = {str(p): sha256(p) for p in exclude}
    if old and (
        old.get("review_manifest_sha256") != review_hash
        or old.get("excluded_inventories", {}) != excluded_hashes
    ):
        raise ValueError("Existing wave belongs to another immutable review")
    completed = {r["episode_hash"]: r for r in old.get("clips", [])}

    def publish():
        write(
            index,
            {
                "schema": "native-six-view-media/v1",
                "review_manifest": str(manifest),
                "review_manifest_sha256": review_hash,
                "eligible": len(rows),
                "excluded_inventories": excluded_hashes,
                "count": len(completed),
                "clips": sorted(completed.values(), key=lambda r: r["file"]),
            },
            immutable=False,
        )

    publish()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job in as_completed(
            [pool.submit(_render, r, root, out, review_hash) for r in rows]
        ):
            clip = job.result()
            if clip["sha256"] in media_ids:
                raise ValueError("Encoded MP4 duplicates another recording")
            media_ids.add(clip["sha256"])
            completed[clip["episode_hash"]] = clip
            publish()
            print(f"{len(completed)}/{len(rows)} {clip['file']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--exclude-inventory", action="append", default=[], type=Path)
    args = parser.parse_args()
    render(
        args.manifest.resolve(),
        args.out.resolve(),
        args.workers,
        [p.resolve() for p in args.exclude_inventory],
    )
