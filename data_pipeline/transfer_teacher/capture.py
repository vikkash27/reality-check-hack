"""Collect native physics trials; replay successful commands and render selected pre-action observations."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from data_pipeline.sim.seeds import check_seed
from data_pipeline.transfer_teacher.expert import Sequence
from training.flux_goals import GOALS, ROLES
from training.playground_fit_data import CAMERAS, HORIZON, frame_array, sha256


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def source_hashes():
    from data_pipeline import transfer_world
    from data_pipeline.sim import teacher
    from data_pipeline.transfer_teacher import expert

    paths = {
        "ik": Path(inspect.getfile(teacher)),
        "writer": Path(__file__),
        "expert": Path(inspect.getfile(expert)),
    }
    for name in ("__init__.py", "catalog.py", "geometry.py", "world.py"):
        paths["world/" + name] = Path(transfer_world.__file__).parent / name
    return {name: sha256(path) for name, path in paths.items()}


def measured(world):
    obs = world.proprio()
    state = np.asarray([*obs["joint_pos"], obs["gripper"]], dtype=float)
    if state.shape != (7,) or not np.isfinite(state).all() or not 0 <= state[-1] <= 1:
        raise ValueError("Invalid measured state")
    return state


def applied(before, after, opening):
    action = np.r_[np.asarray(after) - before, opening]
    if (
        action.shape != (7,)
        or not np.isfinite(action).all()
        or abs(action[:6]).max() > 0.050001
        or not 0 <= opening <= 1
    ):
        raise ValueError("Invalid applied event action")
    return action


def phase_frames(phases):
    """Prefer manipulation transitions and moving midpoints over repeated stationary holds."""
    n = len(phases)
    if n < HORIZON:
        return []
    breaks = [0, *(i for i in range(1, n) if phases[i] != phases[i - 1]), n]
    starts = set()
    for a, b in itertools.pairwise(breaks):
        if phases[a].endswith(".hold"):
            continue
        starts.update((a, (a + b) // 2))
        if a:
            starts.add(a - HORIZON // 2)
    return sorted(t for t in starts if 0 <= t <= n - HORIZON)


def pad_geom_ids(model):
    return {
        g
        for g in range(model.ngeom)
        if "pad" in (model.geom(g).name or "")
        and (model.body(model.geom_bodyid[g]).name or "").startswith("gripper/")
    }


def pad_contacts(world, parts, pads):
    touched = set()
    for c in world.data.contact[: world.data.ncon]:
        if c.dist > 0:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        other = g2 if g1 in pads else g1 if g2 in pads else None
        if other is not None:
            name = parts.get(int(world.model.geom_bodyid[other]))
            if name is not None:
                touched.add(name)
    return touched


def state_hash(world):
    # Compare all physical configuration and velocity, control inputs and the accumulated target.
    h = hashlib.sha256()
    for arr in (world.data.qpos, world.data.qvel, world.data.ctrl, world.target):
        h.update(np.asarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


def trial(world, mj, max_steps):
    world.reset()
    scene = world.teacher_scene()
    required = {g["object"] for g in scene["goals"]}
    bodies = {scene["objects"][name]["body_id"]: name for name in required}
    pads = pad_geom_ids(world.model)
    if not pads:
        raise ValueError("No native gripper pads")
    start_z = {b: world.data.xpos[b, 2] for b in bodies}
    evidence = {name: {"pad_contact_steps": 0, "max_contact_lift_m": 0.0} for name in required}
    teacher = Sequence(world, mj)
    commands, actions, phases, hashes = [], [], [], [state_hash(world)]
    states, targets = [measured(world)], [np.array(world.target).copy()]
    result = world.score()
    if result["success"]:
        raise ValueError("Scene already successful at reset")
    for step in range(max_steps):
        command, phase = teacher.action(step)
        result = world.step(command.tolist())
        touched = pad_contacts(world, bodies, pads)
        for b, name in bodies.items():
            if name in touched:
                ev = evidence[name]
                ev["pad_contact_steps"] += 1
                ev["max_contact_lift_m"] = max(
                    ev["max_contact_lift_m"], float(world.data.xpos[b, 2] - start_z[b])
                )
        targets.append(np.array(world.target).copy())
        actions.append(applied(targets[-2], targets[-1], command[-1]))
        states.append(measured(world))
        commands.append(command)
        phases.append(phase)
        hashes.append(state_hash(world))
        if result["success"] or (
            phase.endswith(".hold")
            and teacher.index == len(teacher.goals) - 1
            and teacher.controller.state.phase_step >= 24
        ):
            break
    success = bool(result["success"])
    contact = all(
        e["pad_contact_steps"] > 0 and e["max_contact_lift_m"] >= 0.035 for e in evidence.values()
    )
    released = not bool(pad_contacts(world, bodies, pads))
    outcome = {
        "success": success,
        "accepted": success and contact and released,
        "released": released,
        "objects": evidence,
        "steps": len(actions),
        "last_phase": phases[-1],
        "world_score": result,
    }
    trace = {
        "command": np.array(commands),
        "action": np.array(actions),
        "state": np.array(states),
        "target": np.array(targets),
        "phase": np.array(phases),
        "state_hash": np.array(hashes),
    }
    return outcome, trace


def rgb(array):
    value = np.asarray(array)
    if value.ndim != 3 or value.shape[2] != 3 or value.dtype != np.uint8:
        raise ValueError("Expected native RGB pixels")
    return frame_array(Image.fromarray(value))[None]


def replay(world, trace, out, meta):
    world.reset()
    starts = set(phase_frames(trace["phase"]))
    if not starts:
        raise ValueError("No valid action windows")
    windows = []
    obs = world.observe()
    goal = {key: rgb(obs["goal"][role]) for key, role in zip(GOALS, ROLES, strict=True)}
    instruction = obs["instruction"].strip()
    if not instruction:
        raise ValueError("Missing instruction")
    for i, command in enumerate(trace["command"]):
        if state_hash(world) != trace["state_hash"][i]:
            raise ValueError(f"Physics replay diverged at {i}")
        if i in starts:
            images = obs["images"] if i == 0 else world.render()
            current = {key: rgb(images[role]) for key, role in zip(CAMERAS, ROLES, strict=True)}
            filename = f"{meta['parent']}_{i:04}.npz"
            path = out / filename
            np.savez_compressed(
                path,
                state=trace["state"][i].astype("f4"),
                action=trace["action"][i : i + HORIZON].astype("f4"),
                **current,
                **goal,
            )
            windows.append(
                dict(
                    meta,
                    file=filename,
                    sha256=sha256(path),
                    frame=i,
                    instruction=instruction,
                    phase=str(trace["phase"][i]),
                    variant="native_ik",
                    source="sim_applied",
                )
            )
        result = world.step(command.tolist())
    if not result["success"] or state_hash(world) != trace["state_hash"][-1]:
        raise ValueError("Replay did not reproduce physical completion")
    return windows


def collect(case, root, engine_dir, max_steps=850):
    from data_pipeline.sim.engine import load, provenance
    from data_pipeline.transfer_world import TransferWorld

    if case.source != "team" or not case.feasible or case.split not in {"development", "validation"}:
        raise ValueError("Collection is limited to preassigned development/validation teacher cases")
    check_seed(case.seed)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / case.case_id
    if dest.exists():
        raise FileExistsError(dest)
    eng = load(engine_dir)
    settings = {"engine_dir": engine_dir, "width": 192, "height": 108}
    meta = {
        "parent": case.case_id,
        "seed": case.seed,
        "scene_group": case.case_id,
        "split": "train" if case.split == "development" else "validation",
        "catalog_split": case.split,
        "panel": "train" if case.split == "development" else "validation_family_object",
        "family": case.family,
        "task": case.family,
        "object_id": case.shape,
    }
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "episode"
        out.mkdir()
        with closing(TransferWorld(case, **settings)) as world:
            outcome, trace = trial(world, eng.mujoco, max_steps)
        runtime = provenance(eng)
        runtime.pop("engine_dir")
        record = {
            "source_sha256": source_hashes(),
            "runtime": runtime,
            "episode": meta,
            "physical": outcome,
            "replayed": False,
            "windows": [],
        }
        np.savez_compressed(out / "trajectory.npz", **trace)
        record["trajectory_sha256"] = sha256(out / "trajectory.npz")
        if outcome["accepted"]:
            with closing(TransferWorld(case, **settings)) as world:
                record["windows"] = replay(world, trace, out, meta)
            record["replayed"] = True
        dump(out / "episode.json", record)
        out.rename(dest)
    return record


def main():
    from data_pipeline.transfer_world import cases

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engine-dir", type=Path, required=True)
    args = p.parse_args()
    matches = [c for c in cases() if c.case_id == args.case]
    if len(matches) != 1:
        p.error("Unknown case")
    row = collect(matches[0], args.out, args.engine_dir)
    print(json.dumps({"case": args.case, "physical": row["physical"], "windows": len(row["windows"])}))


if __name__ == "__main__":
    main()
