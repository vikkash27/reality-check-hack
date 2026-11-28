"""Prepare a native close/lift/hold trace and its collision-only PhysX replay scene."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from data_pipeline.sim.engine import load, provenance
from data_pipeline.sim.teacher import BoltToTrayTeacher
from infra.modal.isaac_workcell_prepare import pose, set_pose, shape


def prepare(engine, out, seed):
    out.mkdir(parents=True, exist_ok=False)
    eng = load(engine)
    env = eng.TabletopEnv("bolt_to_tray")
    env.render = False
    env.configure_episode("three_view", 1200, None)
    env.reset(seed, options={"profile": "public", "room": "workshop"})
    m, d, mj = env.model, env.data, eng.mujoco
    if provenance(eng)["bundle_published_from"] != "60b22acaa2deda6b93b18d8af04e178f62a7c561":
        raise ValueError("Expected current participant pack")
    teacher = BoltToTrayTeacher(env, mj)
    target = env.part_body["bolt"]
    moving = [i for i in range(1, m.nbody) if i < target]
    pads = [i for i in range(m.ngeom) if (m.geom(i).name or "").endswith(("left_pad1", "right_pad1"))]
    pad_bodies = [int(m.geom_bodyid[i]) for i in pads]
    target_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == target}
    frames, first, phase = [], {}, "approach"
    original = mj.mj_step

    def snapshot():
        mj.mj_kinematics(m, d)
        forces = [0., 0.]
        for ci, contact in enumerate(d.contact[:d.ncon]):
            for pi, pad in enumerate(pads):
                if (int(contact.geom1) == pad and int(contact.geom2) in target_geoms
                        or int(contact.geom2) == pad and int(contact.geom1) in target_geoms):
                    wrench = np.zeros(6)
                    mj.mj_contactForce(m, d, ci, wrench)
                    forces[pi] += float(np.linalg.norm(wrench[:3]))
        return dict(phase=phase, time=float(d.time), body_xyz=d.xpos[moving].tolist(),
                    body_quat=d.xquat[moving].tolist(), target_xyz=d.xpos[target].tolist(),
                    target_quat=d.xquat[target].tolist(), tcp_xyz=d.site_xpos[env.tip].tolist(),
                    tcp_matrix=d.site_xmat[env.tip].reshape(3, 3).tolist(), pad_force_N=forces)

    def sample(model, data, *args, **kwargs):
        result = original(model, data, *args, **kwargs)
        if data is d and phase in {"close", "lift", "hold"}:
            frames.append(snapshot())
        return result

    try:
        mj.mj_step = sample
        holding = 0
        for step in range(600):
            delta, opening, proposed = teacher.act(step)
            if proposed == "transfer" or holding:
                phase = "hold"
                delta, opening = np.zeros(6), 0.
                holding += 1
            else:
                phase = proposed
            if phase == "close" and not first:
                first.update(snapshot())
                first["qpos"] = d.qpos.tolist()
                first["qvel"] = d.qvel.tolist()
            result = env.step(eng.schema.JointDelta(values=delta.tolist(), gripper=opening))
            teacher.observe(env.target)
            if holding >= 40 or result.done:
                break
        if not first or not frames:
            raise RuntimeError("No close trace")
    finally:
        mj.mj_step = original

    stage = Usd.Stage.CreateNew(str(out / "contact.usdc"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    paths = {b: f"/World/b{b}" for b in [0, *moving, target]}
    mass = float(m.body_mass[target])
    for b, path in paths.items():
        body = UsdGeom.Xform.Define(stage, path)
        if b in moving:
            i = moving.index(b)
            xyz, quat = first["body_xyz"][i], first["body_quat"][i]
        elif b == target:
            xyz, quat = first["target_xyz"], first["target_quat"]
        else:
            xyz, quat = [0., 0., 0.], [1., 0., 0., 0.]
        set_pose(body, pose(xyz, quat))
        body.GetPrim().SetCustomDataByKey("mujocoBody", m.body(b).name or "world")
        if b != 0:
            rb = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            rb.CreateKinematicEnabledAttr(b != target)
            if b == target:
                ma = UsdPhysics.MassAPI.Apply(body.GetPrim())
                ma.CreateMassAttr(mass)
                ma.CreateCenterOfMassAttr(Gf.Vec3f(*m.body_ipos[b]))
                ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*m.body_inertia[b]))
                ma.CreatePrincipalAxesAttr(Gf.Quatf(float(m.body_iquat[b][0]), Gf.Vec3f(*m.body_iquat[b][1:])))
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            # Fixture has its own mocap body and is included above; sky and room are omitted.
            if b == 0 and not (m.geom(g).name or "").startswith(("table", "pedestal")):
                continue
            item, kind = shape(stage, path + f"/g{g}", m, g, mj)
            UsdPhysics.CollisionAPI.Apply(item.GetPrim())
            if kind == "MESH":
                UsdPhysics.MeshCollisionAPI.Apply(item.GetPrim()).CreateApproximationAttr("convexHull")
            material = UsdShade.Material.Define(stage, path + f"/material{g}")
            physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            physical.CreateStaticFrictionAttr(float(m.geom_friction[g, 0]))
            physical.CreateDynamicFrictionAttr(float(m.geom_friction[g, 0]))
            physical.CreateRestitutionAttr(0.)
            UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()
    held = [f for f in frames if f["phase"] == "hold"]
    report = dict(seed=seed, source="native_MuJoCo_teacher", engine=provenance(eng),
                  timestep_s=float(m.opt.timestep), moving_body_paths=[paths[b] for b in moving],
                  target_path=paths[target], pad_paths=[paths[b] for b in pad_bodies],
                  target_mass_g=1000 * mass, joint_count=int(m.njnt), equality_count=int(m.neq),
                  initial=first, frames=frames, training_eligible=False,
                  native_score=result.score, native_success=result.success,
                  max_lift_mm=1000 * (max(f["target_xyz"][2] for f in frames) - first["target_xyz"][2]),
                  bilateral_samples=sum(all(v > 1e-4 for v in f["pad_force_N"]) for f in frames),
                  peak_pad_force_N=np.max([f["pad_force_N"] for f in frames], axis=0).tolist(),
                  hold_z_drift_mm=1000*(held[-1]["target_xyz"][2]-held[0]["target_xyz"][2]) if held else None,
                  hold_duration_s=len(held)*float(m.opt.timestep),
                  limitations=["Prescribed native body poses; no exported articulation or servo equivalence",
                                "PhysX friction uses native sliding coefficient; torsion/rolling and solref differ"])
    (out / "trace.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    (out / "native-summary.json").write_text(json.dumps({k:v for k,v in report.items() if k not in {"initial", "frames"}}, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}, indent=2)+"\n")
    env.close()
    print(json.dumps({k:v for k,v in report.items() if k in {"seed","max_lift_mm","bilateral_samples","peak_pad_force_N","hold_z_drift_mm","hold_duration_s"}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8625200)
    args = parser.parse_args()
    prepare(args.engine, args.out, args.seed)
