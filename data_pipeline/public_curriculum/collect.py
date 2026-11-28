"""Record participant-wire calls, then independently replay each trajectory before labelling."""

import argparse
import base64
import importlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from data_pipeline.sim import engine
from data_pipeline.sim.replay import wire_action
from training.playground_fit_data import frame_array, sha256
from training.transfer_fit_data import validate

from .protocol import HERE, PACK, ROLES, TEACHER, cases


def write(path, obj):
    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(type(x).__name__)

    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=convert) + "\n")


def runtime():
    import cv2

    cv2.setNumThreads(1)
    eng = engine.load()
    if (eng.dir.parent / "PUBLISHED_FROM").read_text().strip() != PACK:
        raise ValueError("Unexpected participant pack")
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("This collection uses enforced safety")
    teacher = Path(os.environ["PC_TEACHER"]).resolve()
    sys.path.insert(0, str(teacher))
    module, cls = json.loads((teacher / "manifest.json").read_text())[
        "entry_point"
    ].split(":")
    return eng, getattr(importlib.import_module(module), cls)


def verify_inputs():
    teacher = Path(os.environ["PC_TEACHER"])

    def git(*args):
        return (
            subprocess.check_output(["git", "-C", str(teacher), *args]).decode().strip()
        )

    if git("rev-parse", "HEAD") != TEACHER or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Teacher source must be the clean pinned revision")
    extras = set(teacher.rglob("*.py")) - {
        teacher / name for name in git("ls-files").splitlines()
    }
    if extras:
        raise ValueError(f"Unexpected teacher modules: {extras}")
    pins = json.loads(
        (HERE.parents[1] / "evaluation/evidence/run88-handoff/hf-pins.json").read_text()
    )
    weights = Path(os.environ["RC_WEIGHTS_DIR"])
    for name, digest in pins["source_files"].items():
        if sha256(weights / name) != digest:
            raise ValueError(f"Wrong teacher weight {name}")
    return pins


class LayoutRejected(Exception):
    pass


def make_env(eng, case):
    env = eng.TabletopEnv(case["task"])
    env.configure_episode("three_view", 1200, None)
    if case["dx_m"]:
        draw = env._draw_episode

        def translated(*args):
            ep, layout = draw(*args)
            dx = case["dx_m"]
            ep.fixture = replace(ep.fixture, x=ep.fixture.x + dx)
            if not env._home_clear(ep.fixture):
                raise LayoutRejected("translated fixture crosses home clearance")
            xy, xyz = np.array([dx, 0]), np.array([dx, 0, 0])
            ep.clutter_pose = {
                n: (pos + xy, yaw) for n, (pos, yaw) in ep.clutter_pose.items()
            }
            layout = {
                n: replace(s, xy=s.xy + xy, pos=s.pos + xyz) for n, s in layout.items()
            }
            # A rigid translation preserves part/fixture, part/part and grasp clearances.
            from rc_engine.tasks.tabletop import SPAWN_REACH, SPAWN_X, SPAWN_Y, shape_of

            shapes = [s.shape(env._parts[n].part) for n, s in layout.items()]
            shapes += [
                shape_of(env._parts[n].part, pos, yaw)
                for n, (pos, yaw) in ep.clutter_pose.items()
            ]
            for shape in shapes:
                for a, b, r in shape.caps:
                    for x, y in (a, b):
                        if not (
                            SPAWN_X[0] + r <= x <= SPAWN_X[1] - r
                            and SPAWN_Y[0] + r <= y <= SPAWN_Y[1] - r
                            and np.hypot(x, y) <= SPAWN_REACH - r
                        ):
                            raise LayoutRejected(
                                "translated part crosses spawn boundary"
                            )
            return ep, layout

        env._draw_episode = translated
    return env


def reset(env, case):
    return env.reset(case["seed"], options={"profile": "public", "room": case["room"]})


def layout(env):
    parts = {}
    for tp in env.task.parts:
        pos, rot = env.part_pose(tp.name)
        bolt = tp.part.shape == "bolt"
        axis = abs(float(rot[2, 0] if bolt else rot[2, 2]))
        if bolt:
            posture = (
                "lying" if axis < 0.25 else "standing" if axis > 0.9 else "leaning"
            )
        else:
            posture = "flat" if axis > 0.9 else "edge_or_tilted"
        parts[tp.name] = dict(
            asset=tp.part.part_id,
            shape=tp.part.shape,
            posture=posture,
            xyz=pos.tolist(),
            rot=rot.tolist(),
            vertical_axis=axis,
        )
    return dict(
        parts=parts,
        goals=[asdict(g) for g in env.task.goals],
        variation=asdict(env.episode),
        clutter=list(env.active_clutter),
    )


def record(eng, policy, env, case, folder):
    env.render = True
    raw = reset(env, case)
    initial = env.state_hash()
    scene = layout(env)
    calls, sent, hashes, states, targets = [], [], [], [], [env.target.copy()]
    while True:
        t = env.step_count
        packet = eng.schema.encode_obs(env.spec, t, raw, 90)
        packet.pop("task_id")
        packet["episode_id"] = "episode"  # fresh participant per trajectory
        if not t:
            for r in ROLES:
                (folder / f"goal-{r}.jpg").write_bytes(
                    base64.b64decode(packet["goal"][r])
                )
        for r in ROLES:
            (folder / f"{t}-{r}.jpg").write_bytes(base64.b64decode(packet["images"][r]))
        response = policy.act(packet)
        calls.append(dict(frame=t, phase=policy.diagnostics().get("stage", "unknown")))
        actions = eng.schema.parse_action(response)
        for i, action in enumerate(actions):
            states.append([*raw.joint_pos, raw.gripper])
            sent.append([*action.values, action.gripper])
            env.render = i == len(actions) - 1
            result = env.step(action)
            targets.append(env.target.copy())
            hashes.append(env.state_hash())
            raw = result.obs
            if result.done:
                break
        if result.done:
            break
    requested = np.asarray(sent)
    applied = np.column_stack((np.diff(targets, axis=0), requested[:, 6]))
    np.savez_compressed(
        folder / "trajectory.npz",
        requested=requested,
        action=applied,
        target=targets,
        state=states,
        hashes=hashes,
    )
    return dict(
        **case,
        initial_hash=initial,
        scene=scene,
        calls=calls,
        steps=env.step_count,
        score=float(result.score),
        success=bool(result.success),
        protective_stop=env.protective_stop,
        safety_peaks=env.safety_peaks,
        instruction=packet["instruction"],
        trajectory_sha256=sha256(folder / "trajectory.npz"),
        teacher=TEACHER,
        rejection=None
        if result.success
        else (env.protective_stop or "incomplete_at_step_limit"),
    )


def verify(eng, env, case, folder, meta):
    env.render = False
    raw = reset(env, case)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as tr:
        if env.state_hash() != meta["initial_hash"]:
            raise ValueError("Replay reset mismatch")
        data = dict(tr)
    for i, row in enumerate(data["requested"]):
        np.testing.assert_array_equal([*raw.joint_pos, raw.gripper], data["state"][i])
        (action,) = eng.schema.parse_action(wire_action(row))
        before = env.target.copy()
        result = env.step(action)
        actual = np.r_[env.target - before, action.gripper]
        if (
            actual.tobytes() != data["action"][i].tobytes()
            or env.state_hash() != data["hashes"][i]
        ):
            raise ValueError(f"Replay diverged at {i}")
        if result.done != (i + 1 == meta["steps"]):
            raise ValueError(f"Terminal state mismatch at {i}")
        raw = result.obs
    if (result.success, result.score, env.protective_stop) != (
        meta["success"],
        meta["score"],
        meta["protective_stop"],
    ):
        raise ValueError("Replay outcome mismatch")
    return data


def windows(case, folder, meta, data):
    def rgb(name):
        with Image.open(folder / name) as im:
            return frame_array(im)[None]

    rows = []
    goal = {"images.goal_" + r: rgb(f"goal-{r}.jpg") for r in ROLES}
    for call in meta["calls"]:
        t = call["frame"]
        if t + 16 > meta["steps"]:
            continue
        arrays = {
            **goal,
            **{"images." + r: rgb(f"{t}-{r}.jpg") for r in ROLES},
            "state": data["state"][t].astype("float32"),
            "action": data["action"][t : t + 16].astype("float32"),
        }
        validate(arrays)
        name = f"stock-{case['seed']}-{case['variant']}-{t:04}.npz"
        path = folder / name
        np.savez_compressed(path, **arrays)
        with np.load(path, allow_pickle=False) as item:
            if (
                item["action"].tobytes()
                != data["action"][t : t + 16].astype("float32").tobytes()
            ):
                raise ValueError(f"Label byte mismatch: {name}")
        rows.append(
            dict(
                **case,
                **call,
                family=case["task"],
                instruction=meta["instruction"],
                file=name,
                sha256=sha256(path),
                panel="public-stock",
                source="sim_applied",
            )
        )
    return rows


def run(args):
    case, root = args
    if not any(case == planned for arm in ("train", "validation") for planned in cases(arm)):
        raise ValueError("Unplanned episode cannot enter the data collector")
    dest = root / "episodes" / f"{case['seed']}-{case['variant']}"
    if (dest / "episode.json").exists():
        return
    eng, cls = runtime()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as work:
        folder = Path(work) / "episode"
        folder.mkdir()
        env = make_env(eng, case)
        try:
            policy = cls()
            policy.load()
            meta = record(eng, policy, env, case, folder)
        except LayoutRejected as e:
            meta = dict(**case, rejection=str(e), success=False, steps=0)
        finally:
            env.close()
        rows = []
        if meta["steps"]:
            env = make_env(eng, case)
            try:
                data = verify(eng, env, case, folder, meta)
            finally:
                env.close()
            meta["replayed"] = True
            if meta["success"]:
                rows = windows(case, folder, meta, data)
        write(folder / "windows.json", rows)
        write(folder / "episode.json", meta)
        folder.rename(dest)
    print(
        case["seed"],
        case["variant"],
        meta["steps"],
        meta["success"],
        len(rows),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    verify_inputs()
    for shard in range(12):
        batch = [
            c
            for arm in ("train", "validation")
            for c in cases(arm)
            if c["shard"] == shard
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, [(c, args.output) for c in batch]))
        from .publish import publish

        publish(args.output, batch, f"shard-{shard:02}")


if __name__ == "__main__":
    main()
