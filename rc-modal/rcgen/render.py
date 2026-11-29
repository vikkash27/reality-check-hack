"""Minimal sim frame dumper: reset each seed, save the 3 current views plus ground-truth part poses.

Labels (masks / keypoints) are derived from the saved poses + cell.json camera models by the
perception owner; this file only proves the engine runs headless and writes a shard.
"""
import json, os
import numpy as np
from PIL import Image
from rc_engine.tasks import builtin_catalog
from rc_engine.packs import load_packs
from rc_engine.tasks.variation import parse_options


def render_episodes(task_id, seeds, profile, out_dir, packs=None, steps_per_seed=0):
    cat = builtin_catalog()
    if packs:
        load_packs(packs, cat)
    env = cat.make(task_id)
    os.makedirs(out_dir, exist_ok=True)
    try:
        for seed in seeds:
            obs = env.reset(seed, options={"profile": parse_options({"profile": profile})})
            rec = {"task_id": task_id, "seed": seed, "profile": profile,
                   "joint_pos": obs.joint_pos.tolist(), "parts": {}}
            for name in env.part_body:
                pos, rot = env.part_pose(name)
                rec["parts"][name] = {"pos": pos.tolist(), "rot": rot.tolist()}
            for view, img in obs.images.items():
                Image.fromarray(np.asarray(img)).save(f"{out_dir}/{seed:07d}_{view}.jpg", quality=90)
            with open(f"{out_dir}/{seed:07d}.json", "w") as f:
                json.dump(rec, f)
    finally:
        env.close()
    return out_dir
