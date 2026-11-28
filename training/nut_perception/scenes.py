"""Offline paired kit generator, including scorer-only labels and original wire images."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.sim import engine

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ROOMS = ("real_cell", "workshop", "industrial_bay", "office")
SPLITS = {"train": range(973100, 973124), "val": range(974200, 974208),
          "test": range(975300, 975308)}
SIZES = (24, 36)
SEATS = ["tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"]


def room(seed):
    return ROOMS[(seed + seed // 4) % 4]


def description(seed, size):
    rng = np.random.default_rng(seed)
    # Independently sample continuous anchors and swap part identities. A third
    # of layouts put the nuts along a side-view sightline at different depths.
    near = seed % 3 == 0
    a = np.array([rng.uniform(.71, .83), rng.uniform(-.24, -.14)])
    offset = np.array([-.082, -.082]) if near else np.array([-.11, -.095])
    b = a + offset + rng.uniform(-.016, .016, 2)
    anchors = [a, b] if rng.integers(2) else [b, a]
    parts = []
    for i, (s, xy) in enumerate(zip(SIZES, anchors)):
        posture = "on_edge" if (seed + 2*i) % 4 == 0 else "lying"
        parts.append(dict(id=f"m{s}", part=f"nut_m{s}", spawn=dict(
            xy=xy.tolist(), jitter=[.006, .006], yaw_jitter_deg=60, pose=posture)))
    parts.append(dict(id="decoy", part=("washer_m16", "nut_m12", "nut_m30")[seed % 3],
                      spawn=dict(xy=[rng.uniform(.54, .58), rng.uniform(-.095, -.05)],
                                 jitter=[.008, .008], yaw_jitter_deg=60, pose="lying")))
    verb = ("Seat", "Place", "Put", "Insert")[seed % 4]
    return dict(task_id="lab_gray_selection", kind="tabletop", visibility="public",
                instructions=[f"{verb} the M{size} nut in its matching hex pocket."],
                parts=parts, spawn_swap=False, goals=[dict(part=f"m{size}", seat=f"hex_m{size}")],
                decoys=[dict(part=p["id"], not_in=SEATS) for p in parts if p["id"] != f"m{size}"])


def environment(eng, seed, size):
    from rc_engine.tasks.tabletop import TableTask
    return eng.TabletopEnv(TableTask.from_pack(description(seed, size)))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def wire(eng, env, seed):
    env.configure_episode("three_view", 1200, None)
    env.render = True
    raw = env.reset(seed, options={"profile": "public", "room": room(seed)})
    assert env._room_switch.shown == room(seed)
    packet = eng.schema.encode_obs(env.spec, 0, raw, 90)
    return {k: packet[k] for k in ("images", "goal", "proprio", "instruction", "step")}


def labels(env):
    # Segmentation is evaluation metadata only. Count visible geom pixels per
    # camera rather than inferring occlusion from the configured spawn category.
    result = {}
    for name in env.part_body:
        pos, rot = env.part_pose(name)
        result[name] = dict(xy=pos[:2].tolist(), flat=bool(abs(rot[2, 2]) > .7), pixels={})
    renderer = env._renderer(640, 360)
    for role in ("left", "right", "wrist"):
        renderer.update_scene(env.data, camera=role)
        renderer.enable_segmentation_rendering()
        try:
            seg = renderer.render()
            for name in result:
                ids = [geom for geom, part in env._geom_part.items() if part == name]
                result[name]["pixels"][role] = int(np.count_nonzero(
                    (seg[:, :, 1] == 5) & np.isin(seg[:, :, 0], ids)))
        finally:
            renderer.disable_segmentation_rendering()
    return result


def generate(root, split):
    eng = engine.load()
    runtime = engine.provenance(eng)
    if runtime["bundle_published_from"] != PACK:
        raise ValueError("unexpected participant pack")
    cv2.setNumThreads(1)
    rows = []
    for seed in SPLITS[split]:
        paired = []
        for size in SIZES:
            env = environment(eng, seed, size)
            try:
                obs = wire(eng, env, seed)
                truth = labels(env)
                row = dict(parent=seed, split=split, size=size, room=room(seed),
                           parts=truth, spec=description(seed, size), state=env.state_hash(),
                           proprio=obs["proprio"], instruction=obs["instruction"])
                for group in ("images", "goal"):
                    row[group] = {}
                    for role, value in obs[group].items():
                        jpg = base64.b64decode(value)
                        key = hashlib.sha256(jpg).hexdigest()
                        path = root / "jpeg" / (key + ".jpg")
                        if not path.exists():
                            path.write_bytes(jpg)
                        row[group][role] = key
                paired.append(row)
            finally:
                env.close()
        for field in ("images", "parts", "proprio", "state"):
            if paired[0][field] != paired[1][field]:
                raise ValueError(f"unpaired {seed} {field}")
        if paired[0]["goal"] == paired[1]["goal"]:
            raise ValueError("identical goal pictures")
        print(split, seed, flush=True)
        rows.extend(paired)
    (root / (split + ".json")).write_text(json.dumps(dict(runtime=runtime, rows=rows), indent=2) + "\n")


def observation(root, row):
    def read(key):
        data = (root / "jpeg" / (key + ".jpg")).read_bytes()
        if hashlib.sha256(data).hexdigest() != key:
            raise ValueError("corrupt JPEG")
        return base64.b64encode(data).decode()
    return dict(step=0, episode_id="anonymous", instruction=row["instruction"],
                proprio=row["proprio"], **{g: {k: read(v) for k, v in row[g].items()}
                                           for g in ("images", "goal")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("split", choices=SPLITS)
    args = cli.parse_args()
    if (args.root / (args.split + ".json")).exists():
        cli.error("split already exists")
    (args.root / "jpeg").mkdir(exist_ok=True, parents=True)
    generate(args.root, args.split)
