"""Generate perception examples only. All annotations stay in labels.json."""

import argparse
import base64
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

from .constants import CAMERAS, PACK_SHA
from .panel import SPLITS, parent_cases, task_for


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def frame_set(data, root):
    frames = {}
    for view in CAMERAS:
        blob = base64.b64decode(data[view], validate=True)
        name = f"rgb/{sha256(blob).hexdigest()}.jpg"
        path = root / name
        if not path.exists():
            path.write_bytes(blob)
        frames[view] = name
    return frames


def visible_parts(env, state):
    annotations = {part.name: dict(kind=part.part.part_id, xyz=env.part_pose(part.name, state)[0].tolist(),
                                  quaternion_wxyz=env.part_pose(part.name, state)[1].tolist(), views={})
                   for part in env.task.parts}
    renderer = env._renderer(640, 360)
    for view in CAMERAS:
        renderer.update_scene(state, camera=view)
        renderer.enable_segmentation_rendering()
        try:
            seg = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()
        is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        for name, ann in annotations.items():
            geoms = [geom for geom, owner in env._geom_part.items() if owner == name]
            y, x = np.where(is_geom & np.isin(seg[:, :, 0], geoms))
            if len(x):
                ann["views"][view] = dict(pixels=len(x), xy=[float(x.mean()), float(y.mean())],
                                          box=list(map(int, (x.min(), y.min(), x.max(), y.max()))))
    return annotations


def capture_case(parent, goal_index, root, reference):
    task = TableTask.from_pack(task_for(parent, goal_index))
    env = TabletopEnv(task)
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = True
        wire = schema.encode_obs(env.spec, 0, env.reset(
            parent["seed"], options={"profile": "public", "room": parent["room"]}), 90)
        if env._room_switch.shown != parent["room"]:
            raise RuntimeError("Wrong room")
        current = frame_set(wire["images"], root)
        goal = frame_set(wire["goal"], root)
        reset = dict(rgb=current, proprio=wire["proprio"], physics=env.state_hash())
        if reference is not None and reset != reference:
            raise ValueError(f"Paired reset mismatch for {parent['seed']}")
        start = visible_parts(env, env.data) if reference is None else None
        finish = visible_parts(env, env._goal_data)
        chosen, seat = parent["positives"][goal_index]
        seat_xy = list(env.seats[seat].xy)
        if np.linalg.norm(np.asarray(finish[chosen]["xyz"][:2]) - seat_xy) > .045:
            raise ValueError(f"Staged goal part is outside the authored seat: {parent['seed']} {chosen} {seat}")
        if start is not None and parent["family"] == "twins":
            tray = np.asarray(env.seats["tray"].xy)
            relative = min("ab", key=lambda n: np.linalg.norm(np.asarray(start[n]["xyz"][:2]) - tray))
            expected = parent["records"][0]["selector"]
            if (relative == parent["positives"][0][0]) != (expected == "nearer"):
                raise ValueError(f"Relative source ordering changed for {parent['seed']}")
        return reset, goal, start, finish
    finally:
        env.close()


def generate(split, root):
    (root / "rgb").mkdir(parents=True, exist_ok=False)
    observations, labels, prompts, parents = [], [], defaultdict(dict), []
    for p in parent_cases(split):
        reset, first_goal, parts, first_finish = capture_case(p, 0, root, None)
        goals, finishes = [first_goal], [first_finish]
        for i in (1, 2):
            _, goal, _, finish = capture_case(p, i, root, reset)
            goals.append(goal)
            finishes.append(finish)
        parents.append({k: p[k] for k in ("seed", "family", "room", "parts", "positives")} |
                       {"physics": reset["physics"]})
        for row in p["records"]:
            goal_index = row["goal_index"]
            observations.append(dict(id=row["id"], images=reset["rgb"], goal=goals[goal_index],
                                     proprio=reset["proprio"], instruction=row["instruction"]))
            labels.append(dict(id=row["id"], parent=p["seed"], family=p["family"], room=p["room"],
                               expected=row["expected"], actual_goal=p["positives"][goal_index],
                               current_parts=parts, goal_parts=finishes[goal_index],
                               swap=row.get("swap")))
            for phase, frames, prompt in (("source", reset["rgb"], row["source_prompt"]),
                                           ("seat", goals[goal_index], row["seat_prompt"])):
                token = sha256(prompt.encode()).hexdigest()[:16]
                for frame in frames.values():
                    prompts[frame][token] = dict(id=token, prompt=prompt, method="point", max_objects=1)
        print(f"{split} {p['seed']} {p['family']} {p['room']}", flush=True)
    write_json(root / "observations.json", observations)
    write_json(root / "labels.json", labels)
    write_json(root / "packet.json", [{"image": frame, "queries": list(q.values())}
                                      for frame, q in prompts.items()])
    write_json(root / "manifest.json", dict(split=split, pack=PACK_SHA, mujoco=mujoco.__version__,
        cameras=CAMERAS, size=[640, 360], jpeg_quality=90, step=0, parents=parents,
        case_count=len(observations), jpeg_count=len(prompts), query_count=sum(map(len, prompts.values())),
        dataset_kind="visual grounding, no control actions or successful rollouts",
        digests={name: sha256((root / name).read_bytes()).hexdigest()
                 for name in ("observations.json", "labels.json", "packet.json")}))
    for row in observations:
        for frame in {*row["images"].values(), *row["goal"].values()}:
            assert sha256((root / frame).read_bytes()).hexdigest() == Path(frame).stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    if (args.pack / "PUBLISHED_FROM").read_text().strip() != PACK_SHA:
        raise ValueError("Wrong practice pack")
    for split in ([args.split] if args.split else SPLITS):
        generate(split, args.output / split)


if __name__ == "__main__":
    main()
