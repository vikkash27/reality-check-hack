"""Capture synchronised RGB and simulator-only instance masks and metric labels."""

import argparse
import base64
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from rc_engine import schema
from rc_engine.tasks.tabletop import GOAL_ARM_Q, TableTask, TabletopEnv

from .panel import CAMERAS, FINISHES, PACK_SHA, SPLITS, panel, task

WIDTH, HEIGHT = 640, 360


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def annotations(env):
    result = {}
    for index, entry in enumerate(env.task.parts, 1):
        part = entry.part
        pos, quat = env.part_pose(entry.name)
        mat = env.data.xmat[env.part_body[entry.name]].reshape(3,3)
        axis = mat[:, 0 if part.shape == "bolt" else 2]
        elevation = float(np.degrees(np.arcsin(np.clip(abs(axis[2]), 0, 1))))
        size = {"bolt": part.diameter, "nut": part.across_flats, "washer": part.outer_diameter}[part.shape]
        result[entry.name] = dict(id=index, kind=part.shape, asset=part.part_id,
            xyz=pos.tolist(), quaternion=quat.tolist(), axis=axis.tolist(), elevation_deg=elevation,
            size_mm=1000*size, nominal_mm=int(part.part_id.split("m",1)[1].split("x",1)[0]))
    return result


def render_masks(env, view, labels):
    renderer = env._renderer(WIDTH, HEIGHT)
    renderer.update_scene(env.data, camera=view)
    renderer.enable_segmentation_rendering()
    try:
        segmentation = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    geom = segmentation[:,:,1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    mask = np.zeros((HEIGHT,WIDTH), np.uint8)
    visible = {}
    for name,label in labels.items():
        geom_ids = [g for g, part_name in env._geom_part.items() if part_name == name]
        index = geom & np.isin(segmentation[:,:,0], geom_ids)
        mask[index] = label["id"]
        y,x = np.where(index)
        if len(x):
            visible[name] = dict(pixels=len(x), box=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
                                 center=[float(x.mean()),float(y.mean())])
    return mask, visible


def packet(env, root, seed, pose):
    raw = env._obs()
    wire = schema.encode_obs(env.spec, 0, raw, 90)
    rgb, masks, goal, visibility = {}, {}, {}, {}
    labels = annotations(env)
    for view in CAMERAS:
        name = f"{seed}-{pose}-{view}"
        for phase, files in (("images",rgb),("goal",goal)):
            path = f"rgb/{name}-{phase}.jpg"
            (root/path).write_bytes(base64.b64decode(wire[phase][view], validate=True))
            files[view] = path
        array, visibility[view] = render_masks(env,view,labels)
        masks[view] = f"labels/{name}.png"
        Image.fromarray(array).save(root/masks[view])
    return dict(parent=seed, pose=pose, images=rgb, goal=goal, proprio=wire["proprio"],
                instruction=wire["instruction"]), dict(parent=seed, pose=pose, parts=labels,
                    masks=masks, visibility=visibility)


def simulate(parent, root):
    error = None
    for retry in range(64):
        scene = task(parent,retry)
        try:
            specification = TableTask.from_pack(scene)
        except ValueError as exc:
            error = exc
            continue
        break
    else:
        raise ValueError(f"No clear authored spawn for {parent.seed}: {error}")
    env = TabletopEnv(specification)
    try:
        env.configure_episode("three_view",1200,None)
        env.render = False
        env.reset(parent.seed, options={"profile":"public","room":parent.room})
        if env._room_switch.shown != parent.room:
            raise RuntimeError(f"Room unavailable for {parent.seed}")
        finish = FINISHES[parent.finish]
        if finish is not None:
            color,specular,shine = finish
            for name in env.part_body:
                mat = env.model.material(f"mat_{name}").id
                env.model.mat_rgba[mat,:3] = color
                env.model.mat_specular[mat] = specular
                env.model.mat_shininess[mat] = shine
        env.render = True
        obs, labels = packet(env,root,parent.seed,"home")
        observations, truths = [obs], [labels]
        if parent.parked_probe:
            env.data.qpos[:6] = GOAL_ARM_Q
            env.data.qvel[:6] = 0.
            mujoco.mj_forward(env.model,env.data)
            obs, labels = packet(env,root,parent.seed,"parked")
            observations.append(obs)
            truths.append(labels)
        return observations, truths, dict(asdict(parent), spawn_retry=retry, parts=scene["parts"])
    finally:
        env.close()


def capture(split, root):
    (root/"rgb").mkdir(parents=True)
    (root/"labels").mkdir()
    observations, truths, parents = [], [], []
    for idx,parent in enumerate(panel(split)):
        obs,labels,record = simulate(parent,root)
        observations.extend(obs)
        truths.extend(labels)
        parents.append(record)
        if idx % 12 == 0:
            print(split, idx+1, parent.seed, flush=True)
    write_json(root/"observations.json",observations)
    write_json(root/"truth.json",truths)
    inventory = {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
                 for path in sorted(root.rglob("*")) if path.is_file()}
    write_json(root/"manifest.json",dict(split=split, pack=PACK_SHA, mujoco=mujoco.__version__,
        parents=parents, observations=len(observations), files=inventory,
        provenance="Organiser public engine, same render state for current RGB and masks",
        parked="Public goal arm pose applied as a camera probe; synthetic view sibling, no action trajectory"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pack",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("split",choices=SPLITS)
    args = parser.parse_args()
    if (args.pack/"PUBLISHED_FROM").read_text().strip() != PACK_SHA:
        raise ValueError("Engine pack mismatch")
    capture(args.split,args.output/args.split)


if __name__=="__main__":
    main()
