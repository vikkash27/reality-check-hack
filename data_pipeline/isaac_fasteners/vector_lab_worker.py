"""Step three independent physical articulations using native actuator targets under Isaac Lab."""
import argparse
import json
from pathlib import Path
import subprocess
import traceback

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics import PhysxCfg

ROOT = Path("/tmp/rc-vector")


def emit(event, **fields):
    print("VECTOR " + json.dumps(dict(event=event, **fields)), flush=True)


def experiment(cfg, args, packet):
    cases = packet["cases"]
    with launch_simulation(cfg, args):
        import numpy as np
        import omni.physics.tensors as tensors
        import omni.usd
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

        sim = SimulationContext(cfg)
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        src = Usd.Stage.Open(str(ROOT/"vector.usdc"))
        Sdf.CopySpec(src.GetRootLayer(), "/World", stage.GetRootLayer(), "/World")
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        stage.SetStartTimeCode(0.)
        stage.SetEndTimeCode(10000.)
        for c in cases:
            api = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(c["base"]))
            api.CreateSolverPositionIterationCountAttr(64)
            api.CreateSolverVelocityIterationCountAttr(8)
            api.CreateEnabledSelfCollisionsAttr(False)
            for path in c["gravcomp"]:
                PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path)).CreateDisableGravityAttr(True)
            for eq in c["mimic"]:
                mimic = PhysxSchema.PhysxMimicJointAPI.Apply(stage.GetPrimAtPath(eq["a"]), "rotX")
                mimic.CreateReferenceJointRel().SetTargets([eq["b"]])
                mimic.CreateGearingAttr(eq["gearing"])
                mimic.CreateOffsetAttr(eq["offset_deg"])
            for path in [c["target"]]+[pad["body"] for pad in c["pads"]]:
                PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                col.CreateContactOffsetAttr(.0006)
                col.CreateRestOffsetAttr(0.)
        sim.reset()
        view = tensors.create_simulation_view("numpy", stage_id=ctx.get_stage_id())
        group = view.create_articulation_view("/World/e*/robot/b2")
        names = list(group.shared_metatype.dof_names)
        paths = list(group.prim_paths)
        if set(paths) != {c["base"] for c in cases} or set(names) != set(cases[0]["joints"]):
            raise RuntimeError(f"Unexpected articulation paths or DOFs {paths} {names}")
        by_path = {c["base"]:c for c in cases}
        ordered = [by_path[p] for p in paths]
        order = [int(n[1:]) for n in names]
        ids = np.arange(len(ordered), dtype=np.uint32)
        group.set_dof_armatures(np.array([np.array(c["armature"])[order] for c in ordered],dtype=np.float32),ids)
        targets = group.get_dof_position_targets().copy()
        objects = [view.create_rigid_body_view(c["target"]) for c in ordered]
        pads = [[view.create_rigid_body_view(p["body"]) for p in c["pads"]] for c in ordered]
        offsets = [[UsdGeom.Xformable(stage.GetPrimAtPath(p["shape"])).GetLocalTransformation().ExtractTranslation()
                    for p in c["pads"]] for c in ordered]
        contacts = [[view.create_rigid_contact_view([p["body"]], [[c["target"]]], max_contact_data_count=128)
                     for p in c["pads"]] for c in ordered]
        def pad_centers(ei):
            centers = []
            for body_view, delta in zip(pads[ei],offsets[ei]):
                body = body_view.get_transforms()[0]
                quat = Gf.Quatd(float(body[6]),Gf.Vec3d(*map(float,body[3:6])))
                centers.append(np.asarray(quat.Transform(delta))+body[:3]-ordered[ei]["shift"])
            return np.array(centers)

        cache = UsdGeom.XformCache()
        overlays = []
        for ei,c in enumerate(ordered):
            expected = np.array([cache.GetLocalToWorldTransform(src.GetPrimAtPath(p["shape"])).ExtractTranslation()
                                 for p in c["pads"]])-c["shift"]
            errors = np.linalg.norm(pad_centers(ei)-expected,axis=1)*1000
            target_err = 1000*np.linalg.norm(objects[ei].get_transforms()[0,:3]-c["shift"]-c["initial_xyz"])
            overlay = dict(seed=c["seed"], pad_error_mm=errors.tolist(), target_error_mm=float(target_err),
                           passes_2mm=bool(max(max(errors),target_err)<2.))
            overlays.append(overlay)
        emit("preaction_overlay", measurements=overlays)
        emit("articulated", envs=group.count, dofs=names, paths=paths,
             contact_views=[[(k.sensor_count,k.filter_count) for k in pair] for pair in contacts],
             native_steps=[len(c["frames"]) for c in ordered], sim=type(sim).__module__)
        rows = [[] for c in ordered]
        for step in range(max(len(c["frames"]) for c in ordered)):
            for ei,c in enumerate(ordered):
                command = c["frames"][min(step,len(c["frames"])-1)]["ctrl"]
                for j in range(6):
                    targets[ei,names.index(f"j{j}")] = command[j]-c["qzero"][j]
                for j in (6,10):
                    targets[ei,names.index(f"j{j}")] = -.8*command[6]/255.-c["qzero"][j]
            group.set_dof_position_targets(targets,ids)
            sim.step(render=False)
            measured = group.get_dof_positions().copy()
            if not np.isfinite(measured).all():
                raise ValueError("Nonfinite joint configuration")
            for ei,c in enumerate(ordered):
                if step >= len(c["frames"]):
                    continue
                xyz = objects[ei].get_transforms()[0,:3].copy()-c["shift"]
                normal = [float(np.linalg.norm(v.get_normal_contact_force_matrix(dt=packet["dt"]))) for v in contacts[ei]]
                centers = pad_centers(ei).tolist()
                q = measured[ei,np.argsort(order)] + c["qzero"]
                rows[ei].append(dict(xyz=xyz.tolist(), q=q.tolist(), phase=c["frames"][step]["phase"],
                                     pad_normal_N=normal,pad_xyz=centers))
            if step % 200 == 0:
                emit("sample", step=step, z=[r[-1]["xyz"][2] for r in rows], normals=[r[-1]["pad_normal_N"] for r in rows])
        record = dict(env_count=group.count, dof_names=names, device=cfg.device, simulation=type(sim).__module__,
                      stage_id=ctx.get_stage_id(), preaction_overlay=overlays, cases=[dict(seed=c["seed"], frames=r) for c,r in zip(ordered,rows)])
        (ROOT/"result.json").write_text(json.dumps(record,allow_nan=False,separators=(",",":")))
        emit("complete", envs=group.count, frames=[len(r) for r in rows])


def main():
    p = argparse.ArgumentParser()
    add_launcher_args(p)
    args = p.parse_args()
    packet = json.loads((ROOT/"cases.json").read_text())
    cfg = SimulationCfg(dt=packet["dt"],device=args.device,physics=PhysxCfg())
    emit("start", gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],text=True).strip())
    try:
        experiment(cfg,args,packet)
    except Exception as exc:
        emit("error", message=repr(exc), detail=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
