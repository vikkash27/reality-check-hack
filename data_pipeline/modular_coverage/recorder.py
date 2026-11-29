"""Two-pass attempt recorder: retain every attempt, render only verified success.

Cloud entry: record_parent(bundle, engine, parent, output, max_steps=1200).
Observation at t labels the actual post-action commanded target at t+1, not the
measured next joint position. Applied event increments are retained separately.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROLES = ("wrist", "left", "right")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def labels(before, after, gripper):
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    if (
        before.shape != (6,)
        or after.shape != (6,)
        or not np.isfinite([before, after]).all()
    ):
        raise ValueError("command targets must be six finite values")
    if not 0 <= gripper <= 1:
        raise ValueError("invalid absolute gripper command")
    return np.r_[after, gripper], np.r_[after - before, gripper]


def measured(raw):
    return [*map(float, raw.joint_pos), float(raw.gripper)]


def admission(success, replay_verified, protective_stop):
    return bool(success and replay_verified and not protective_stop)


def record_trace(env, raw, teacher, schema, max_steps, rows=None):
    """Record one fast attempt. Works with engine or instrumented test environment."""
    rows = [] if rows is None else rows
    result = None
    initial_target = env.target.copy()
    initial_hash = env.state_hash()
    for step in range(max_steps):
        requested, phase = teacher.act(step)
        requested = np.asarray(requested, dtype=float)
        if requested.shape != (7,) or not np.isfinite(requested).all():
            raise ValueError("teacher action must be finite7")
        (action,) = schema.parse_action(
            {
                "type": "joint_delta",
                "values": requested[:6].tolist(),
                "gripper": float(requested[6]),
            }
        )
        state = measured(raw)
        before = env.target.copy()
        row = {
            "timestamp": step / 20,
            "observation_state": state,
            "requested_increment": requested.tolist(),
            "command_target_before": before.tolist(),
            "phase": phase,
            "status": "requested_not_applied",
        }
        rows.append(row)
        result = env.step(action)
        target, applied = labels(before, env.target, float(action.gripper))
        row.update(
            command_target=target.tolist(),
            applied_increment=applied.tolist(),
            state_hash_after=env.state_hash(),
            status="applied",
        )
        raw = result.obs
        if result.done:
            break
    return rows, result, initial_target.tolist(), initial_hash


def verify_render(env, raw, rows, initial_hash, schema, output):
    """Fresh reset and requested-action replay; save aligned three current/goal PNGs."""
    from PIL import Image

    if env.state_hash() != initial_hash:
        raise ValueError("fresh reset hash differs")
    goal_dir = output / "goal"
    goal_dir.mkdir()
    goals = {}
    for role, image in env.episode_goal.frames().items():
        path = goal_dir / (role + ".png")
        Image.fromarray(image).save(path)
        goals[role] = str(path.relative_to(output))
    result = None
    for step, row in enumerate(rows):
        if step % 100 == 0:
            print(json.dumps(dict(stage="render_replay", frame=step, total_frames=len(rows))), flush=True)
        images = {}
        if set(raw.images) != set(ROLES):
            raise ValueError("missing current camera views")
        np.testing.assert_array_equal(measured(raw), row["observation_state"])
        for role in ROLES:
            array = np.asarray(raw.images[role])
            if array.dtype != np.uint8 or array.shape != (360, 640, 3):
                raise ValueError("expected uint8 RGB640x360")
            path = output / "images" / role / f"{step:06d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(path)
            images[role] = str(path.relative_to(output))
        requested = row["requested_increment"]
        (action,) = schema.parse_action(
            {"type": "joint_delta", "values": requested[:6], "gripper": requested[6]}
        )
        before = env.target.copy()
        result = env.step(action)
        target, applied = labels(before, env.target, float(action.gripper))
        np.testing.assert_array_equal(target, row["command_target"])
        np.testing.assert_array_equal(applied, row["applied_increment"])
        if env.state_hash() != row["state_hash_after"]:
            raise ValueError(f"replay hash differs at{step}")
        if result.done != (step + 1 == len(rows)):
            raise ValueError("replay terminal boundary differs")
        row["images"] = images
        raw = result.obs
    if not result or not result.success or env.protective_stop:
        raise ValueError("replay did not verify successful completion")
    return goals


def teacher_identity(name):
    if name not in ("baseline", "truth-v1"):
        raise ValueError("teacher must be baseline or truth-v1")
    files = ["teacher_adapter.py"] + (["expert.py"] if name == "truth-v1" else [])
    hashes = {f: sha(Path(__file__).with_name(f)) for f in files}
    for filename in ("teacher.py", "fixture_bolt_teacher.py", "nut_teacher.py"):
        hashes["sim/" + filename] = sha(Path(__file__).parents[1] / "sim" / filename)
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {
        "teacher": name,
        "teacher_revision": revision,
        "teacher_files_sha256": hashes,
    }


def record_parent(
    bundle, engine, parent, output, max_steps=1200, *, teacher="baseline"
):
    """Record an immutable planned parent; no external teacher assets are required.

    Cloud caller must set RC_SAFETY_STOP=enforce. Raises on stale/unplanned inputs,
    otherwise writes episode.json for success, unsupported and failed attempts.
    This is not a promise that any of the newly generated tasks will be solved.
    """
    from .selection import training_parents

    identity = teacher_identity(teacher)
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("set RC_SAFETY_STOP=enforce for demonstrations")
    bundle = Path(bundle)
    output = Path(output)
    expected = training_parents(
        bundle,
        engine,
        parent["task_id"],
        parent["profile"],
        1,
        parent["raw_seed_offset"],
    )[0]
    if parent != expected:
        raise ValueError("unplanned or changed parent metadata")
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("set RC_SAFETY_STOP=enforce for collection")
    if not 1 <= max_steps <= 1200:
        raise ValueError("max_steps must be1–1200")
    expected_engine = json.loads((bundle / "validation_native.json").read_text())[
        "engine_files_sha256"
    ]
    for relative, expected_hash in expected_engine.items():
        if sha(Path(engine) / relative) != expected_hash:
            raise ValueError(
                "engine differs from validated participant pack: " + relative
            )
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(engine).resolve()))
    import mujoco
    from rc_engine.tasks import Catalog
    from rc_engine.packs import load_packs
    from rc_engine import schema
    from .teacher_adapter import ExistingTeachers

    catalog = Catalog()
    load_packs(bundle / "packs/train_v1", catalog)
    metadata = {
        **parent,
        **identity,
        "schema_version": "rc-teacher-v1",
        "episode_id": parent["parent_id"],
        "source_split": parent["split"],
        "split": "train",
        "source": "simulator_teacher",
        "fps": 20,
        "room_id": parent["room"],
        "success": False,
        "accepted": False,
        "replay_verified": False,
        "protective_stop": None,
        "frames": [],
        "goal_images": {},
        "started_unix": time.time(),
        "action_convention": "action is actual post-action commanded joint target in radians plus absolute opening; metadata retains exact applied target increments",
        "code_sha256": {
            name: sha(Path(__file__).with_name(name))
            for name in ["recorder.py", "teacher_adapter.py"]
        },
        "reused_teacher_sha256": {
            str(path): sha(path)
            for path in [
                Path(__file__).parents[1] / "sim/teacher.py",
                Path(__file__).parents[1] / "sim/fixture_bolt_teacher.py",
                Path(__file__).parents[1] / "sim/nut_teacher.py",
            ]
        },
        "engine_files_sha256": {
            name: sha(Path(engine) / name)
            for name in ["rc_engine/tasks/tabletop.py", "rc_engine/schema.py"]
        },
    }
    rows = []
    env = None
    try:
        env = catalog.make(parent["task_id"])
        env.render = False
        env.configure_episode("three_view", max_steps, None)
        raw = env.reset(parent["seed"], {"profile": parent["profile"]})
        if env.episode.room != parent["room"] or env.episode.room == "office":
            raise ValueError("unexpected room")
        metadata["instruction"] = env.spec.instruction
        metadata["phrase_id"] = hashlib.sha256(
            env.spec.instruction.encode()
        ).hexdigest()[:16]
        metadata["goals"] = [
            dict(part=g.part, seat=g.seat, on=g.on, pose=g.pose) for g in env.task.goals
        ]
        metadata["initial_command_target"] = env.target.tolist()
        if teacher == "truth-v1":
            from .expert import SimulatorTruthExpert

            teacher_policy = SimulatorTruthExpert(env, mujoco)
        else:
            teacher_policy = ExistingTeachers(env, mujoco)
        stage_start = time.monotonic()
        rows, result, initial_target, initial_hash = record_trace(
            env, raw, teacher_policy, schema, max_steps, metadata["frames"]
        )
        metadata["physics_seconds"] = time.monotonic() - stage_start
        print(json.dumps(dict(stage="physics_complete", seconds=metadata["physics_seconds"], steps=len(rows), success=bool(result and result.success))), flush=True)
        metadata.update(
            initial_command_target=initial_target,
            initial_hash=initial_hash,
            success=bool(result and result.success),
            protective_stop=env.protective_stop,
            score=float(result.score) if result else 0,
            quality=float(result.quality) if result else 0,
            steps=len(rows),
            rejection=None
            if result and result.success
            else "incomplete_or_protective_stop",
        )
        metadata["frames"] = rows
        if metadata["success"] and not env.protective_stop:
            env.close()
            env = catalog.make(parent["task_id"])
            env.render = True
            env.configure_episode("three_view", max_steps, None)
            raw = env.reset(parent["seed"], {"profile": parent["profile"]})
            stage_start = time.monotonic()
            metadata["goal_images"] = verify_render(
                env, raw, rows, initial_hash, schema, output
            )
            metadata["replay_render_seconds"] = time.monotonic() - stage_start
            metadata["replay_verified"] = True
        metadata["accepted"] = admission(
            metadata["success"],
            metadata["replay_verified"],
            metadata["protective_stop"],
        )
    except Exception as exc:
        from data_pipeline.sim.teacher import UnsupportedScene

        metadata["unsupported"] = isinstance(exc, UnsupportedScene)
        metadata.update(
            rejection=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            accepted=False,
        )
    finally:
        if env:
            env.close()
        metadata["elapsed_seconds"] = time.time() - metadata["started_unix"]
        metadata["steps"] = len(metadata["frames"])
        metadata["status"] = (
            "accepted"
            if metadata["accepted"]
            else ("unsupported" if metadata.get("unsupported") else "rejected")
        )
        dump(output / "episode.json", metadata)
    return metadata


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--parents", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--teacher", choices=["baseline", "truth-v1"], default="baseline")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip only complete immutable attempts with identical parent and teacher lineage",
    )
    a = p.parse_args()
    counts = {
        "attempted": 0,
        "successful": 0,
        "accepted": 0,
        "rejected": 0,
        "unsupported": 0,
    }
    parents = [json.loads(s) for s in a.parents.read_text().splitlines() if s.strip()]
    for parent in parents:
        destination = a.output / parent["parent_id"]
        if a.resume and (destination / "episode.json").is_file():
            from training.modular_imitation.records import validate_episode

            result, _ = validate_episode(destination / "episode.json")
            for key in (
                "parent_id",
                "task_id",
                "seed",
                "profile",
                "room",
                "source_manifest_sha256",
                "source_pack_sha256",
            ):
                if result.get(key) != parent[key]:
                    raise ValueError("Resume parent lineage differs: " + key)
            if any(result.get(k) != v for k, v in teacher_identity(a.teacher).items()):
                raise ValueError("Resume teacher lineage differs")
        else:
            result = record_parent(
                a.bundle, a.engine, parent, destination, a.max_steps, teacher=a.teacher
            )
        counts["attempted"] += 1
        counts["successful"] += int(result["success"])
        counts["unsupported"] += int(result.get("unsupported", False))
        counts["accepted" if result["accepted"] else "rejected"] += 1
        print(
            json.dumps(
                {
                    "parent_id": parent["parent_id"],
                    "accepted": result["accepted"],
                    "rejection": result.get("rejection"),
                }
            ),
            flush=True,
        )
    dump(a.output / "attempt_summary.json", counts)


if __name__ == "__main__":
    main()
