"""Isolated headless drop and tipping diagnostics on the same native workcell."""
import argparse
import json
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine
from .assets import sha
from .panel import task_for


def probe(eng, env, asset, seed, condition):
    kind = asset["kind"]
    env.render = False
    env.reset(seed, options={"profile": "public", "room": "workshop"})
    data, model = env.data, env.model
    joint = model.joint("part_" + kind + "_free")
    dof = int(joint.dofadr[0])
    dt = model.opt.timestep
    if kind == "washer":
        tray = env.seats["tray"]
        # Fixed release point for both geometries. Offset is measured from the
        # centre to the positive local X lip. A negative gap overlaps the lip.
        gap_mm = condition
        xy = tray.world([tray.half[0] - .030 - gap_mm / 1000, 0])
        xyz = [*xy, tray.top_z + .030]
        angle = np.deg2rad(12)
        env._set_part(data, kind, np.array(xyz), np.array([np.cos(angle/2), 0, np.sin(angle/2), 0]))
        data.qvel[dof:dof+6] = 0
        stimulus = dict(clearance_from_30mm_reference_mm=gap_mm, initial_height_over_lip_mm=30,
                        initial_tilt_deg=12)
    else:
        # Same lateral force at 12 mm above COM for 30 ms in the axis
        # direction of each reset. Applied as force and equivalent world torque.
        stimulus = dict(force_N=condition, duration_ms=30, lever_arm_mm=12)
    eng.mujoco.mj_forward(model, data)
    xyz, rot = env.part_pose(kind)
    start = xyz.copy()
    force = condition * rot[:, 2].copy()
    body = env.part_body[kind]
    for step in range(round(1.0 / dt)):
        if kind == "nut":
            wrench = data.xfrc_applied[body]
            wrench[:] = 0
            if step < round(0.030 / dt):
                wrench[:3] = force
                wrench[3:] = np.cross([0, 0, .012], force)
        eng.mujoco.mj_step(model, data)
    eng.mujoco.mj_forward(model, data)
    xyz, rot = env.part_pose(kind)
    axis = abs(float(rot[2, 2]))
    row = dict(asset=asset["id"], seed=seed, stimulus=stimulus, start_m=start.tolist(), finish_m=xyz.tolist(),
               drift_xy_mm=float(np.linalg.norm(xyz[:2] - start[:2]) * 1000), abs_axis_z=axis,
               final_speed_m_s=float(np.linalg.norm(data.qvel[dof:dof+3])))
    if kind == "washer":
        row["tray_xy_clearance_mm"] = 1000 * float(np.min(tray.half - np.abs(tray.local(xyz)))) - asset["dimensions"]["outside_mm"]/2
        row["native_pose_ok"] = bool(env.evaluate().goals[0].pose_ok)
    else:
        row["tipped_flat"] = axis > .95
    return row


def run(args):
    eng = engine.load(args.engine)
    from rc_engine.tasks import tabletop as tt
    manifest = args.assets / "assets.json"
    rows = []
    for asset in json.loads(manifest.read_text())["assets"]:
        env = eng.TabletopEnv(task_for(tt, asset, args.assets))
        try:
            for condition in ((-3, 5) if asset["kind"] == "washer" else (.2, .8)):
                rows.append(probe(eng, env, asset, 8172500, condition))
        finally:
            env.close()
    return dict(split="transfer_only_physics_diagnostic", training_eligible=False, stock_demo_count=0,
                assets_sha256=sha(manifest), runtime=engine.provenance(eng), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "engine"):
        parser.add_argument("--"+arg, type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))
