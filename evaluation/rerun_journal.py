"""Convert practice-runner episode journals into a Rerun recording for step-by-step review.

The official runner writes one JSONL journal per episode with ``--journal-dir``. Judged-mode
journals (``--judged``) hold, per control step, the proprioception, the action the policy sent,
request latency, clamps and held steps, plus a packed simulator snapshot. Camera JPEGs are only
journaled when the runner keeps image bodies; otherwise pass ``--engine`` with a local engine
started with ``RC_ENGINE_REPLAY=1`` and the frames are re-rendered from the recorded snapshots.

    python -m evaluation.rerun_journal .local/runs/x/journals --out .local/runs/x/review.rrd
    python -m evaluation.rerun_journal episode-0.jsonl --spawn
    python -m evaluation.rerun_journal journals/ --engine http://127.0.0.1:18473 --render-every 5 --out r.rrd

Then open the file with ``rerun review.rrd`` (``pip install rerun-sdk``). Development only: the
judged policy never imports this module.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.request import Request, urlopen

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
CAMERAS = ("wrist", "left", "right")
STEP_SECONDS = 0.05  # 20 Hz control


@dataclass
class Frame:
    """Everything known about one control step (the observation the policy saw at that step)."""
    proprio: dict[str, Any] | None = None
    images: dict[str, bytes] = field(default_factory=dict)
    sim_state: dict[str, Any] | None = None
    action: dict[str, Any] | None = None  # the single joint_delta applied at this step
    chunk_len: int | None = None  # set on the step a policy call started
    act_ms: float | None = None
    events: list[tuple[str, str]] = field(default_factory=list)  # (level, text)


@dataclass
class Episode:
    path: Path
    task_id: str = "unknown"
    seed: int | None = None
    instruction: str = ""
    camera_configuration: str = "three_view"
    camera_poses: Any = None
    goal: dict[str, bytes] = field(default_factory=dict)
    frames: dict[int, Frame] = field(default_factory=dict)
    end: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        seed = "x" if self.seed is None else self.seed
        return f"{self.task_id}_s{seed}"

    def frame(self, step: int) -> Frame:
        return self.frames.setdefault(int(step), Frame())


def read_records(path: Path) -> list[dict[str, Any]]:
    """Parse a JSONL journal; a crash can leave a torn last line, which is skipped."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _jpeg_dict(value: Any) -> dict[str, bytes]:
    """Base64 JPEG bodies keyed by camera role; digests and omitted markers are ignored."""
    out: dict[str, bytes] = {}
    if isinstance(value, dict):
        for role, body in value.items():
            if isinstance(body, str) and len(body) > 64 and not body.startswith("<omitted"):
                try:
                    out[role] = base64.b64decode(body, validate=True)
                except (ValueError, TypeError):
                    pass
    return out


def expand_state(compact: dict[str, Any]) -> dict[str, Any]:
    """Inverse of the runner's ``compact_state``: float64 little-endian, zlib, base64."""
    out = {k: v for k, v in compact.items() if k not in ("state_z", "state_n")}
    if "state_z" in compact:
        raw = zlib.decompress(base64.b64decode(compact["state_z"]))
        out["state"] = list(struct.unpack(f"<{len(raw) // 8}d", raw))
    return out


def _actions(action: Any) -> list[dict[str, Any]]:
    if not isinstance(action, dict):
        return []
    if action.get("type") == "action_chunk":
        return [a for a in action.get("actions") or [] if isinstance(a, dict)]
    return [action]


def _observe(episode: Episode, step: int, obs: Any) -> None:
    if not isinstance(obs, dict):
        return
    frame = episode.frame(step)
    if isinstance(obs.get("proprio"), dict):
        frame.proprio = obs["proprio"]
    frame.images.update(_jpeg_dict(obs.get("images")))
    if not episode.goal:
        episode.goal = _jpeg_dict(obs.get("goal"))
    if not episode.instruction and isinstance(obs.get("instruction"), str):
        episode.instruction = obs["instruction"]


def parse_episode(path: Path) -> Episode:
    episode = Episode(path=path)
    for record in read_records(path):
        kind, step = record.get("type"), record.get("step")
        if kind == "episode_start":
            episode.task_id = str(record.get("task_id") or episode.task_id)
            episode.seed = record.get("seed")
            episode.camera_configuration = record.get("camera_configuration") or "three_view"
            episode.camera_poses = record.get("camera_poses")
        elif kind == "reset":
            response = record.get("response") or {}
            _observe(episode, 0, response.get("observation"))
            if isinstance(response.get("simulator_state"), dict):
                episode.frame(0).sim_state = response["simulator_state"]
        elif kind in ("policy_request", "policy_request_full") and isinstance(step, int):
            # The /act body is the flat observation plus episode_id and step.
            try:
                body = json.loads(record.get("body") or "{}")
            except json.JSONDecodeError:
                body = {}
            if isinstance(body, dict):
                _observe(episode, step, body)
        elif kind == "engine_response" and isinstance(step, int):
            # The observation in a /step response is what the policy sees on the next step.
            response = record.get("response") or {}
            _observe(episode, step + 1, response.get("observation"))
            if isinstance(response.get("simulator_state"), dict):
                episode.frame(step + 1).sim_state = response["simulator_state"]
        elif kind == "final_observation" and isinstance(step, int):
            _observe(episode, step, record.get("observation"))
        elif kind == "step" and isinstance(step, int):
            if episode.seed is None:
                episode.seed = record.get("seed")
            if episode.task_id == "unknown" and record.get("task_id"):
                episode.task_id = str(record["task_id"])
            actions = _actions(record.get("action"))
            applied = record.get("applied")
            count = applied if isinstance(applied, int) and applied >= 0 else len(actions)
            for index, action in enumerate(actions[:max(count, 1) if actions else 0]):
                episode.frame(step + index).action = action
            start = episode.frame(step)
            start.chunk_len = len(actions)
            total = (record.get("act_ms") or {}).get("total")
            if isinstance(total, (int, float)):
                start.act_ms = float(total)
            if record.get("success"):
                start.events.append(("INFO", f"success reported at step {step}"))
        elif kind == "clamped_action" and isinstance(step, int):
            episode.frame(step).events.append(("WARN", "action clamped by the runner"))
        elif kind == "held_action" and isinstance(step, int):
            episode.frame(step).events.append(("WARN", f"held step: {record.get('reason', 'unknown')}"))
        elif kind == "act_failed" and isinstance(step, int):
            detail = record.get("error") or record.get("failure") or record.get("code") or ""
            episode.frame(step).events.append(("ERROR", f"/act failed {detail}".strip()))
        elif kind == "episode_end":
            episode.end = record
    return episode


def journal_paths(inputs: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(path.rglob("episode-*.jsonl")) or sorted(path.rglob("*.jsonl")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"no journal at {path}")
    return paths


def render_frames(episode: Episode, engine: str, every: int) -> int:
    """Fill missing camera frames from recorded snapshots via the engine's replay endpoint."""
    rendered = 0
    url = engine.rstrip("/") + "/render"
    for step in sorted(episode.frames):
        frame = episode.frames[step]
        if frame.images or frame.sim_state is None or (step % every and step != max(episode.frames)):
            continue
        body = {"task_id": episode.task_id, "simulator_state": expand_state(frame.sim_state),
                "camera_configuration": episode.camera_configuration}
        if episode.camera_poses is not None:
            body["camera_poses"] = episode.camera_poses
        request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as response:
            reply = json.load(response)
        frame.images = _jpeg_dict(reply.get("images"))
        if not episode.goal:
            episode.goal = _jpeg_dict(reply.get("goal"))
        rendered += 1
    return rendered


def summary_text(episode: Episode) -> str:
    end = episode.end
    lines = [f"# {episode.name}", "", f"**Instruction:** {episode.instruction or '(not journaled)'}", ""]
    for key in ("outcome", "end_reason", "steps", "policy_seconds", "wall_seconds", "failure_code",
                "message", "held_steps", "safety_peaks"):
        if key in end:
            lines.append(f"- **{key}:** {end[key]}")
    lines.append(f"- **journal:** `{episode.path}`")
    return "\n".join(lines)


def log_episode(rr, episode: Episode, prefix: str) -> None:
    rr.log(f"{prefix}/summary", rr.TextDocument(summary_text(episode), media_type="text/markdown"), static=True)
    for role, jpeg in episode.goal.items():
        rr.log(f"{prefix}/goal/{role}", rr.EncodedImage(contents=jpeg, media_type="image/jpeg"), static=True)
    for name in JOINTS:
        rr.log(f"{prefix}/joint_pos/{name}", rr.SeriesLines(names=name), static=True)
        rr.log(f"{prefix}/action_delta/{name}", rr.SeriesPoints(names=name, marker_sizes=1.5), static=True)
    palm: list[list[float]] = []
    for step in sorted(episode.frames):
        frame = episode.frames[step]
        rr.set_time("step", sequence=step)
        rr.set_time("sim_time", duration=step * STEP_SECONDS)
        for role, jpeg in frame.images.items():
            rr.log(f"{prefix}/camera/{role}", rr.EncodedImage(contents=jpeg, media_type="image/jpeg"))
        proprio = frame.proprio or {}
        for name, value in zip(JOINTS, proprio.get("joint_pos") or []):
            rr.log(f"{prefix}/joint_pos/{name}", rr.Scalars(value))
        for name, value in zip(JOINTS, proprio.get("joint_vel") or []):
            rr.log(f"{prefix}/joint_vel/{name}", rr.Scalars(value))
        if isinstance(proprio.get("gripper"), (int, float)):
            rr.log(f"{prefix}/gripper/opening", rr.Scalars(proprio["gripper"]))
        ee = proprio.get("ee_pos")
        if isinstance(ee, list) and len(ee) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in ee):
            palm.append(ee)
            rr.log(f"{prefix}/palm/position", rr.Points3D([ee], radii=0.01))
            rr.log(f"{prefix}/palm/trail", rr.LineStrips3D([palm], radii=0.003))
            for axis, value in zip("xyz", ee):
                rr.log(f"{prefix}/palm_xyz/{axis}", rr.Scalars(value))
        if frame.action:
            for name, value in zip(JOINTS, frame.action.get("values") or []):
                rr.log(f"{prefix}/action_delta/{name}", rr.Scalars(value))
            if isinstance(frame.action.get("gripper"), (int, float)):
                rr.log(f"{prefix}/gripper/target", rr.Scalars(frame.action["gripper"]))
        if frame.act_ms is not None:
            rr.log(f"{prefix}/timing/act_ms", rr.Scalars(frame.act_ms))
        if frame.chunk_len is not None:
            rr.log(f"{prefix}/timing/chunk_len", rr.Scalars(frame.chunk_len))
        for level, text in frame.events:
            rr.log(f"{prefix}/events", rr.TextLog(text, level=level))
    if episode.end:
        last = max(episode.frames) if episode.frames else 0
        rr.set_time("step", sequence=last)
        level = "INFO" if episode.end.get("outcome") == "success" else "WARN"
        rr.log(f"{prefix}/events", rr.TextLog(f"episode end: {episode.end.get('outcome')}", level=level))


def blueprint(rrb, prefixes: list[str]):
    tabs = []
    for prefix in prefixes:
        cameras = rrb.Horizontal(*[rrb.Spatial2DView(origin=f"{prefix}/camera/{r}", name=r) for r in CAMERAS])
        goals = rrb.Horizontal(*[rrb.Spatial2DView(origin=f"{prefix}/goal/{r}", name=f"goal {r}") for r in CAMERAS])
        plots = rrb.Tabs(
            rrb.TimeSeriesView(origin=f"{prefix}/joint_pos", name="joint pos"),
            rrb.TimeSeriesView(origin=f"{prefix}/action_delta", name="action delta"),
            rrb.TimeSeriesView(origin=f"{prefix}/gripper", name="gripper"),
            rrb.TimeSeriesView(origin=f"{prefix}/palm_xyz", name="palm xyz"),
            rrb.TimeSeriesView(origin=f"{prefix}/timing", name="timing"),
            rrb.TimeSeriesView(origin=f"{prefix}/joint_vel", name="joint vel"),
        )
        side = rrb.Vertical(
            rrb.TextDocumentView(origin=f"{prefix}/summary", name="summary"),
            rrb.Spatial3DView(origin=f"{prefix}/palm", name="palm path"),
            rrb.TextLogView(origin=f"{prefix}/events", name="events"),
        )
        tabs.append(rrb.Horizontal(rrb.Vertical(cameras, goals, plots, row_shares=[2, 1, 2]), side,
                                   column_shares=[3, 1], name=prefix.rsplit("/", 1)[-1]))
    return rrb.Blueprint(rrb.Tabs(*tabs), collapse_panels=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("journals", nargs="+", help="episode-N.jsonl files or directories holding them")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", help="write a .rrd recording here (default: review.rrd)")
    target.add_argument("--spawn", action="store_true", help="open the Rerun viewer directly")
    parser.add_argument("--engine", help="local engine URL with RC_ENGINE_REPLAY=1 to re-render camera frames")
    parser.add_argument("--render-every", type=int, default=5, help="re-render every Nth step (default 5)")
    args = parser.parse_args(argv)
    if args.render_every < 1:
        parser.error("--render-every must be at least 1")
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError:
        print("rerun-sdk is not installed: pip install rerun-sdk", file=sys.stderr)
        return 2

    episodes = [parse_episode(path) for path in journal_paths(args.journals)]
    if not episodes:
        print("no journals found", file=sys.stderr)
        return 2
    seen: dict[str, int] = {}
    prefixes = []
    for episode in episodes:
        if args.engine:
            count = render_frames(episode, args.engine, args.render_every)
            print(f"{episode.name}: rendered {count} frames", file=sys.stderr)
        n = seen[episode.name] = seen.get(episode.name, 0) + 1
        prefixes.append(f"episodes/{episode.name}" + (f"_{n}" if n > 1 else ""))

    rr.init("reality_check_review", spawn=args.spawn)
    if not args.spawn:
        rr.save(args.out or "review.rrd")
    rr.send_blueprint(blueprint(rrb, prefixes))
    for episode, prefix in zip(episodes, prefixes):
        log_episode(rr, episode, prefix)
        images = sum(1 for f in episode.frames.values() if f.images)
        print(f"{prefix}: {len(episode.frames)} steps, {images} with camera frames, "
              f"outcome {episode.end.get('outcome', 'unknown')}", file=sys.stderr)
    if not args.spawn:
        print(f"wrote {args.out or 'review.rrd'}; open it with: rerun {args.out or 'review.rrd'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
