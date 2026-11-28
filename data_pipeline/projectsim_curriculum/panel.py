"""Held-out native CPU rollouts for local Project Sim derivatives; one physical decoy per case."""
import argparse
import gzip
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import episode
from evaluation.challengers.nut_pose_scale.bench import Instrument, digest
from .assets import sha

# Balance target/decoy sides using spawn_swap, with matched seed and room per shape pair.
SEEDS = {"washer": (8172400, 8172401), "nut": (8172410, 8172411)}
SPLIT = "transfer_only_heldout"


def task_for(tt, asset, directory):
    kind = asset["kind"]
    path = directory / asset["mesh"]
    if sha(path) != asset["sha256"]:
        raise ValueError(f"Altered mesh {path}")
    dim = asset["dimensions"]
    height = dim["thickness_mm"] / 1000
    if kind == "washer":
        seat, pose, decoy = "tray", "lying", "nut_m24"
        instruction = "Place the washer in the tray."
        diameter = dim["outside_mm"] / 1000
        dimensions = dict(outer_diameter=diameter, hole=dim["bore_mm"] / 1000)
    else:
        seat, pose, decoy = "hex_m24", "on_edge", "washer_m33"
        instruction = "Seat the M24 nut in its matching hex pocket."
        diameter = dim["across_flats_mm"] / 1000
        dimensions = dict(across_flats=diameter, hole=dim["bore_vertex_diameter_mm"] / 1000)
    part = tt.Part(asset["id"], kind, (tt.Cylinder(diameter / 2, height / 2),),
                   mesh_path=path.resolve(), thickness=height, **dimensions)
    parts = [dict(id=kind, part=part.part_id,
                  spawn=dict(xy=[.72, -.24], jitter=[.018, .014], yaw_jitter_deg=65, pose=pose)),
             dict(id="decoy", part=decoy,
                  spawn=dict(xy=[.54, -.28], jitter=[.018, .014], yaw_jitter_deg=65, pose="lying"))]
    spec = dict(task_id="dex17_" + kind, kind="tabletop", visibility="hidden", wire_id="1", instructions=[instruction],
                parts=parts, spawn_swap=True, goals=[dict(part=kind, seat=seat)],
                decoys=[dict(part="decoy", not_in=[seat])])
    return tt.TableTask.from_json(spec, default_visibility="hidden", kit={**tt.KIT, part.part_id: part})


def pose(env, name):
    xyz, rot = env.part_pose(name)
    return dict(xyz_m=xyz.tolist(), axis_z=rot[:, 2].tolist())


def rollout(eng, tt, policy, asset, assets, seed, folder):
    kind = asset["kind"]
    room = ("workshop", "office")[seed % 2]
    task = task_for(tt, asset, assets)
    env = eng.TabletopEnv(task)
    try:
        meter = Instrument(env)
        journal_path = folder / f"{asset['id']}-{seed}.jsonl.gz"
        start = {}
        with gzip.open(journal_path, "wt", compresslevel=1) as stream:
            def log(event):
                stream.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")

            def step(action):
                before = env.target.copy()
                result = meter.step(action)
                log(dict(step=env.step_count-1, event="step",
                         applied=[*(env.target - before), action.gripper],
                         requested=[*action.values, action.gripper]))
                return result

            env.step = step
            act = policy.act

            def capture(packet):
                if packet["step"] == 0:
                    start.update({name: pose(env, name) for name in (kind, "decoy")})
                log(dict(event="observation", **{k: v for k, v in packet.items()
                                                if k != "goal" or packet["step"] == 0}))
                return act(packet)

            policy.act = capture
            row = episode(eng, env, policy, room, seed, "anonymous")

        geoms = [i for i in range(env.model.ngeom) if env.model.geom(i).name.startswith(f"part_{kind}_hit_")]
        expected = tt._WASHER_SEGMENTS if kind == "washer" else 1
        if len(geoms) != expected or not np.all(env.model.geom_contype[geoms]):
            raise ValueError("Target has unexpected active collision geometry")
        if kind == "nut" and abs(start[kind]["axis_z"][2]) > 0.2:
            raise ValueError("Expected an edge-on settled reset")
        row.update(asset=asset["id"], block=kind, start=start,
                   final_poses={name: pose(env, name) for name in start},
                   mass_g=1000 * env.mass(kind), collider_count=len(geoms),
                   rgba=env.model.mat_rgba[env.model.material("mat_"+kind).id].tolist(),
                   inertia_kg_m2=env.model.body("part_"+kind).inertia.tolist(),
                   pinch_steps=dict(meter.pinch_steps), pinch_lift_mm=meter.lift_mm,
                   hold=env.hold, stop=env.protective_stop, decoys_clear=env.last_eval.decoys_clear,
                   journal=journal_path.name, journal_sha256=sha(journal_path))
        return row
    finally:
        env.close()


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    eng = engine.load(args.engine)
    from rc_engine.tasks import tabletop as tt

    source = args.policy.resolve()
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), name)
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    manifest = args.assets / "assets.json"
    record = dict(split=SPLIT, training_eligible=False, stock_demo_count=0,
                  policy_revision=subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip(),
                  policy_digest=digest(source), weights_digest=digest(args.weights), runtime=engine.provenance(eng),
                  opencv=cv2.__version__, safety="enforce", assets_sha256=sha(manifest), rows=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging:
        folder = Path(staging) / "panel"
        folder.mkdir()
        for asset in json.loads(manifest.read_text())["assets"]:
            for seed in SEEDS[asset["kind"]]:
                policy = constructor()
                policy.load()
                row = rollout(eng, tt, policy, asset, args.assets, seed, folder)
                record["rows"].append(row)
                print(asset["id"], seed, row["success"], row["score"], row["steps"], flush=True)
        (folder / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        folder.rename(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "policy", "weights", "out", "engine"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())
