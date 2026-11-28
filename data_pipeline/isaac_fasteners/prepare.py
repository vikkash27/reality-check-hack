"""Export current-pack fastener layouts and their matched native camera labels."""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from pxr import Sdf

from data_pipeline.sim import engine
from infra.modal import isaac_workcell_prepare as usd
from training.nut_perception import scenes

SHARDS = {
    "pilot": (8832000, 8, 6),
    "coverage-a": (8832100, 24, 20),
    "coverage-b": (8832200, 24, 20),
    "coverage-c": (8832300, 24, 20),
    "coverage-d": (8832400, 24, 20),
}
CLASSES = ("background", "table", "pedestal", "arm", "gripper", "fixture", "m24", "m36", "decoy", "washer")
PHASES = ("images", "goal")
TARGET_SIZES = (24, 36, 36, 24, 24, 36, 36, 24)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_record(eng, env, seed, size, split, output):
    packet = scenes.wire(eng, env, seed)
    truth = scenes.labels(env)
    physical = {part.name: dict(geometry=part.part.part_id, mass_g=1000 * env.mass(part.name),
                                dimensions_mm=[1000 * part.part.across_flats, 1000 * part.part.thickness],
                                axis_z=env.part_pose(part.name)[1][:, 2].tolist())
                for part in env.task.parts}
    cameras = {}
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        layout = usd.prototype(folder, env.model, eng.mujoco)
        prototype = f"prototype_{seed}.usdc"
        fk = {}
        states = {"images": env.data, "goal": env._goal_data}
        for phase, data in states.items():
            key = seed if phase == "images" else seed + 10_000_000
            state = SimpleNamespace(model=env.model, data=data, tip=env.tip,
                                    part_body=env.part_body, active_clutter=env.active_clutter)
            row = usd.export_seed(folder, state, eng, key, layout)
            layer = Sdf.Layer.FindOrOpen(str(folder / f"seed_{key}.usdc"))
            layer.UpdateExternalReference("./prototype.usdc", "./" + prototype)
            layer.Save()
            fk[phase] = max(max(values.values()) for values in row["fk"].values())
            cameras[phase] = {}
            for role in usd.ROLES:
                camera = env.model.camera(role)
                cameras[phase][role] = dict(xyz_m=data.cam_xpos[camera.id].tolist(),
                                            camera_to_world=data.cam_xmat[camera.id].reshape(3, 3).tolist(),
                                            fov_y_degrees=float(camera.fovy[0]))
        (folder / "prototype.usdc").rename(folder / prototype)
        for path in folder.iterdir():
            (output / path.name).write_bytes(path.read_bytes())
    images = {}
    for phase in PHASES:
        images[phase] = {}
        for role, encoded in packet[phase].items():
            filename = f"native_{seed}_{phase}_{role}.jpg"
            (output / filename).write_bytes(base64.b64decode(encoded, validate=True))
            images[phase][role] = filename
    return dict(parent=seed, split=split, size=size, room=scenes.room(seed),
                spec=scenes.description(seed, size), state=env.state_hash(), proprio=packet["proprio"],
                instruction=packet["instruction"], parts=truth, physical=physical, native=images,
                phases={"images": seed, "goal": seed + 10_000_000}, cameras=cameras,
                camera_paths={role: path.removeprefix("/Cell") for role, path in layout[1].items()},
                fk_max=fk, geom_counts=layout[-1])


def prepare(output, shard, engine_path):
    cv2.setNumThreads(1)
    eng = engine.load(engine_path)
    runtime = engine.provenance(eng)
    if runtime.pop("bundle_published_from") != scenes.PACK:
        raise ValueError("Requires the current organiser pack at 60b22ac")
    runtime["bundle_published_from"] = scenes.PACK
    runtime.pop("engine_dir")
    usd.CLASSES = CLASSES
    start, count, n_train = SHARDS[shard]
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, seed in enumerate(range(start, start + count)):
        size = TARGET_SIZES[index % len(TARGET_SIZES)]
        env = scenes.environment(eng, seed, size)
        try:
            row = make_record(eng, env, seed, size, "train" if index < n_train else "val", output)
            records.append(row)
            print(shard, seed, size, row["parts"][f"m{size}"], flush=True)
        finally:
            env.close()
    manifest = dict(version="isaac-fastener-perception-v1", runtime=runtime, shard=shard, cases=records,
                    split_counts=dict(Counter(row["split"] for row in records)), roles=usd.ROLES,
                    size=usd.SIZE, classes=CLASSES,
                    files={p.name: sha(p.read_bytes()) for p in sorted(output.iterdir())})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--shard", choices=SHARDS, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.out, args.shard, args.engine)
