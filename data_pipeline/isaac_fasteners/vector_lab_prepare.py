"""Freeze development-only native close/lift/hold/release commands and a matching articulated stage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from data_pipeline.isaac_fasteners.seat_fit import PACK
from data_pipeline.projectsim_curriculum.panel import task_for
from data_pipeline.sim import engine
from data_pipeline.sim.seeds import check_seed
from data_pipeline.sim.teacher import BoltToTrayTeacher, Phase, frame_from_x
from infra.modal.isaac_workcell_prepare import pose, set_pose, shape

CASES = ((13717011, "nut_shallow_chamfer", 8, .0), (13717012, "nut_deep_chamfer", 32, .0015),
         (13717013, "washer_narrow_rim", 67, -.001))
DT = .005


def dump(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


class ProbeTeacher(BoltToTrayTeacher):
    def _plan(self):
        xyz, rot = self.env.part_pose("target")
        initial_axis = self.site_pose(self.q_target)[1][:, 0]
        axis = rot[:, 0].copy()
        if axis @ initial_axis < 0:
            axis *= -1
        rot = frame_from_x(axis)
        xy = xyz[:2] + rot[:2, 1] * self.lateral_offset
        low = self.reach + (.001 if self.part.part.shape == "washer" else .002)
        def position(z):
            return np.r_[xy, z]
        return [Phase("approach", 1., position(low+.12), rot, speed=.008, wait=20),
                Phase("descend", 1., position(low), rot, speed=.003, wait=25),
                Phase("close", 0., wait=20), Phase("lift", 0., position(low+.075), rot, speed=.003, wait=20),
                Phase("hold", 0., wait=25), Phase("release", 1., wait=22),
                Phase("end", 1., wait=1000)]

    def _on_phase_end(self):
        pass


def joint_frames(joint, m, d, parent, child, xyz, joint_orientation, paths, shift):
    for slot, body in ((0, parent), (1, child)):
        if body is None:
            p, r = xyz + shift, joint_orientation
        else:
            getattr(joint, f"CreateBody{slot}Rel")().SetTargets([paths[body]])
            rotation = Gf.Rotation(Gf.Quatd(*map(float, d.xquat[body])))
            p = d.xmat[body].reshape(3, 3).T @ (xyz - d.xpos[body])
            r = joint_orientation * rotation.GetInverse()
        getattr(joint, f"CreateLocalPos{slot}Attr")(Gf.Vec3f(*p))
        q = Gf.Quatf(r.GetQuat())
        if not np.isfinite(q.GetLength()) or abs(q.GetLength()-1) > 1e-5:
            raise ValueError(f"Invalid joint frame at {joint.GetPath()}, slot {slot}")
        getattr(joint, f"CreateLocalRot{slot}Attr")(q)


def stage_case(stage, env, mj, index, target):
    m, d = env.model, env.data
    prefix = f"/World/e{index}"
    shift = np.array([index*3., 0., 0.])
    robot = [b for b in range(1, m.nbody) if b < m.body("fixture").id and m.body_mass[b] > 0.]
    base = robot[0]
    paths = {b: prefix+f"/robot/b{b}" for b in robot}
    paths.update({target: prefix+"/target", 0: prefix+"/table"})
    joint_names = [f"j{i}" for i in range(14)]
    roles = {}
    disable_gravity = []
    for b, path in paths.items():
        body = UsdGeom.Xform.Define(stage, path)
        set_pose(body, pose(d.xpos[b]+shift, d.xquat[b]))
        if b:
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(float(m.body_mass[b]))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(*m.body_ipos[b]))
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*m.body_inertia[b]))
            mass.CreatePrincipalAxesAttr(Gf.Quatf(*map(float, m.body_iquat[b])))
            if m.body_gravcomp[b] == 1:
                disable_gravity.append(path)
        for g in np.where(m.geom_bodyid == b)[0]:
            collides = bool(m.geom_contype[g] or m.geom_conaffinity[g])
            visual_target = b == target and not collides
            if not collides and not visual_target:
                continue
            name = m.geom(g).name
            if not b and not name.startswith(("table", "pedestal")):
                continue
            item, kind = shape(stage, path+f"/g{g}", m, g, mj)
            if not collides:
                continue
            if name.endswith(("left_pad1", "right_pad1")):
                roles[name.rsplit("/", 1)[-1]] = dict(body=path, shape=str(item.GetPath()), geom=int(g))
            UsdPhysics.CollisionAPI.Apply(item.GetPrim())
            if kind == "MESH":
                UsdPhysics.MeshCollisionAPI.Apply(item.GetPrim()).CreateApproximationAttr("convexHull")
            material = UsdShade.Material.Define(stage, path+f"/mat{g}")
            physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            physical.CreateStaticFrictionAttr(float(m.geom_friction[g, 0]))
            physical.CreateDynamicFrictionAttr(float(m.geom_friction[g, 0]))
            physical.CreateRestitutionAttr(0.)
            UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(material, materialPurpose="physics")

    for b in robot:
        parent = int(m.body_parentid[b])
        while parent and parent not in robot:
            parent = int(m.body_parentid[parent])
        j = int(m.body_jntadr[b])
        if j >= 0:
            joint = UsdPhysics.RevoluteJoint.Define(stage, prefix+"/robot/"+joint_names[j])
            joint.CreateAxisAttr("X")
            rest = d.qpos[m.jnt_qposadr[j]]
            lo, hi = np.degrees(m.jnt_range[j]-rest)
            joint.CreateLowerLimitAttr(float(lo))
            joint.CreateUpperLimitAttr(float(hi))
            xyz = d.xanchor[j]
            direction = Gf.Rotation(Gf.Vec3d(1,0,0), Gf.Vec3d(*d.xaxis[j]))
            if j < 6 or j in (6,10):
                if j < 6:
                    k, c, cap = m.actuator_gainprm[j,0], -m.actuator_biasprm[j,2], m.actuator_forcerange[j,1]
                else:
                    # Native split tendon applies half the torque to each synchronised driver.
                    k, c, cap = 500., 2., 3.1
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(float(k*np.pi/180))
                drive.CreateDampingAttr(float(c*np.pi/180))
                drive.CreateMaxForceAttr(float(cap))
                drive.CreateTargetPositionAttr(0.)
            elif m.jnt_stiffness[j] > 0.:
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
                drive.CreateStiffnessAttr(float(m.jnt_stiffness[j]*np.pi/180))
                drive.CreateDampingAttr(float(m.dof_damping[m.jnt_dofadr[j]]*np.pi/180))
                drive.CreateTargetPositionAttr(float(np.degrees(m.qpos_spring[m.jnt_qposadr[j]]-rest)))
        else:
            joint = UsdPhysics.FixedJoint.Define(stage, prefix+f"/robot/fixed{b}")
            xyz = d.xpos[b]
            direction = Gf.Rotation(Gf.Quatd(1.))
        joint_frames(joint, m, d, parent or None, b, xyz, direction, paths, shift)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(paths[base]))
    mimic = []
    for eq in range(m.neq):
        a, b = int(m.eq_obj1id[eq]), int(m.eq_obj2id[eq])
        if m.eq_type[eq] == mj.mjtEq.mjEQ_CONNECT and a in robot and b in robot:
            link = UsdPhysics.SphericalJoint.Define(stage, prefix+f"/closure{eq}")
            link.CreateExcludeFromArticulationAttr(True)
            for slot, body in enumerate((a,b)):
                getattr(link, f"CreateBody{slot}Rel")().SetTargets([paths[body]])
                getattr(link, f"CreateLocalPos{slot}Attr")(Gf.Vec3f(*m.eq_data[eq,3*slot:3*slot+3]))
        elif m.eq_type[eq] == mj.mjtEq.mjEQ_JOINT and 0 <= a < 14 and 0 <= b < 14:
            coeff = m.eq_data[eq,:2]
            constant = d.qpos[a]-coeff[1]*d.qpos[b]-coeff[0]
            mimic.append(dict(a=prefix+"/robot/"+joint_names[a], b=prefix+"/robot/"+joint_names[b],
                              gearing=float(-coeff[1]), offset_deg=float(np.degrees(constant))))
    return dict(base=paths[base], armature=m.dof_armature[:14].tolist(), gravcomp=disable_gravity,
                joints=joint_names, native_joint_names=[m.joint(i).name for i in range(14)],
                qzero=d.qpos[:14].tolist(), target=paths[target], mimic=mimic,
                pads=[roles[k] for k in ("left_pad1", "right_pad1")], shift=shift.tolist())


def native(stage, eng, spec, assets, index):
    from rc_engine.tasks import tabletop as tt
    seed, name, yaw, lateral = CASES[index]
    check_seed(seed)
    part = task_for(tt, spec, assets).parts[0].part
    goal = "tray" if spec["kind"] == "washer" else "hex_m24"
    scene = dict(task_id="local_vector_grasp", kind="tabletop", visibility="public", instructions=["Lift the target."],
                 parts=[dict(id="target", part=name, spawn=dict(xy=[.67+.018*index,-.26+.016*index], pose="lying", yaw_deg=yaw)),
                        dict(id="decoy", part="nut_m36", spawn=dict(xy=[.53,-.32], pose="lying"))],
                 goals=[dict(part="target", seat=goal)], decoys=[dict(part="decoy", not_in=[goal])])
    env = eng.TabletopEnv(tt.TableTask.from_json(scene, default_visibility="public",kit={**tt.KIT,name:part}))
    env.configure_episode("three_view", 1200, None)
    env.render = False
    env.reset(seed, options={"profile":"public","room":"workshop"})
    if not env.enforce_safety_stop:
        raise ValueError("Safety interlock disabled")
    teacher = ProbeTeacher.__new__(ProbeTeacher)
    teacher.lateral_offset = lateral
    teacher.__init__(env, eng.mujoco)
    m,d,mj = env.model, env.data,eng.mujoco
    target = env.part_body["target"]
    reset = env.state_hash()
    kinds = [(m.geom(g).name,mj.mjtGeom(int(m.geom_type[g])).name) for g in np.where(m.geom_bodyid==target)[0] if m.geom_contype[g]]
    rows, desc = [], None
    old = mj.mj_step

    def record(*args, **kw):
        result = old(*args, **kw)
        if desc is None or args[1] is not d:
            return result
        normal = [0., 0.]
        for ci, contact in enumerate(d.contact[:d.ncon]):
            a,b = int(contact.geom1),int(contact.geom2)
            for pi, pad in enumerate(desc["pads"]):
                if (a == pad["geom"] and m.geom_bodyid[b] == target) or (b == pad["geom"] and m.geom_bodyid[a] == target):
                    wrench = np.empty(6)
                    mj.mj_contactForce(m,d,ci,wrench)
                    normal[pi] += max(0.,float(wrench[0]))
        mj.mj_kinematics(m,d)
        rows.append(dict(phase=phase, ctrl=d.ctrl.tolist(), q=d.qpos[:14].tolist(), xyz=d.xpos[target].tolist(),
                         pad_normal_N=normal, pad_xyz=[d.geom_xpos[p["geom"]].tolist() for p in desc["pads"]]))
        return result
    try:
        mj.mj_step = record
        for step in range(500):
            delta, opening, phase = teacher.act(step)
            if phase == "end":
                break
            if phase == "close" and desc is None:
                desc = stage_case(stage,env,mj,index,target)
                initial = d.xpos[target].copy().tolist()
            state = env.step(eng.schema.JointDelta(values=delta.tolist(), gripper=opening))
            teacher.observe(env.target)
            if state.done:
                break
        if desc is None or not rows:
            raise ValueError(f"No close phase for {name}, stop={env.protective_stop}")
        return dict(seed=seed, name=name, split="development_diagnostic_only", training_eligible=False,
                    reset_hash=reset, source=spec, yaw_deg=yaw, lateral_offset_m=lateral,
                    native_score=state.score,native_task_success=state.success, native_stop=env.protective_stop,
                    native_decoys_clear=bool(env.last_eval.decoys_clear),native_safety_peaks=env.safety_peaks,
                    active_colliders=kinds, mass_kg=env.mass("target"), initial_xyz=initial, **desc, frames=rows)
    finally:
        mj.mj_step = old
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    eng = engine.load(args.engine)
    runtime = engine.provenance(eng)
    if runtime["bundle_published_from"] != PACK:
        raise ValueError("Unexpected engine revision")
    stage = Usd.Stage.CreateNew(str(args.out/"vector.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.Xform.Define(stage,"/World")
    assets = json.loads((args.assets/"assets.json").read_text())
    by_name = {a["id"]:a for a in assets["assets"]}
    cases = [native(stage,eng,by_name[name],args.assets,index) for index,(_,name,_,_) in enumerate(CASES)]
    stage.GetRootLayer().Save()
    for c in cases:
        print(c["seed"], c["name"], c["native_stop"], len(c["frames"]), flush=True)
    dump(args.out/"cases.json", dict(runtime=runtime, cases=cases, dt=DT, asset_origin=assets["origin"],
                                     catalog_revision=assets["upstream_revision"], attribution=assets["attribution"]))
    dump(args.out/"manifest.json", {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.out.iterdir()})


if __name__ == "__main__":
    main()
