"""Independently verify native mesh files, pose identity and the USD dynamics boundary."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from pxr import Usd, UsdPhysics

from data_pipeline.sim.engine import load


def audit(run, engine):
    manifest = json.loads((run / "pack/manifest.json").read_text())
    eng = load(engine)
    env = eng.TabletopEnv(manifest["task"])
    rows = []
    try:
        for c in manifest["cases"]:
            seed = c["seed"]
            raw = env.reset(seed)
            wire = eng.schema.encode_obs(env.spec, 0, raw, 90)
            del wire["task_id"]
            wire["episode_id"] = "episode"
            wire_hash = hashlib.sha256(
                json.dumps(wire, sort_keys=True).encode()
            ).hexdigest()
            tgt = env.task.goals[0].part
            part = env._parts[tgt].part
            path = part.mesh_path.resolve()
            asset = str(path.relative_to(engine.resolve() / "rc_engine/assets"))
            mesh_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if mesh_hash != manifest["asset_sha256"][asset]:
                raise ValueError(asset)
            row = {
                "seed": seed,
                "asset": asset,
                "sha256": mesh_hash,
                "split": manifest["split"],
                "native_rgb_packet_sha256": wire_hash,
                "part_body": env.model.body(env.part_body[tgt]).name,
                "mass_kg": float(env.model.body_mass[env.part_body[tgt]]),
                "actuators": [env.model.actuator(i).name for i in range(env.model.nu)],
                "joint_types": dict(Counter(j["type"] for j in c["joints"])),
            }
            if tgt == "bolt":
                row["bolt_geometry_world_m"] = {
                    k: v.tolist() for k, v in env.bolt_points(tgt).items()
                }
            elif tgt == "washer":
                row["washer_outer_diameter_m"] = part.outer_diameter
            row["usd"] = {}
            for group, state in (("current", env.data), ("goal", env._goal_data)):
                if (
                    hashlib.sha256(state.qpos.tobytes()).hexdigest()
                    != c["poses"][group]["qpos_sha256"]
                ):
                    raise ValueError(f"Fresh engine pose mismatch for {seed} {group}")
                stage = Usd.Stage.Open(str(run / "pack" / f"seed_{seed}_{group}.usdc"))
                prims = list(stage.Traverse())
                counts = {
                    api.__name__: sum(p.HasAPI(api) for p in prims)
                    for api in (
                        UsdPhysics.RigidBodyAPI,
                        UsdPhysics.ArticulationRootAPI,
                        UsdPhysics.CollisionAPI,
                    )
                }
                counts["joints"] = sum(p.IsA(UsdPhysics.Joint) for p in prims)
                counts["target_meshes"] = [
                    str(p.GetPath())
                    for p in prims
                    if tgt in (p.GetAttribute("semantics:labels:class").Get() or [])
                ]
                if not counts["target_meshes"] or not counts["CollisionAPI"]:
                    raise ValueError(f"Incomplete transfer for {seed}")
                row["usd"][group] = counts
            rows.append(row)
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "engine", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(audit(args.run, args.engine), indent=2) + "\n")
