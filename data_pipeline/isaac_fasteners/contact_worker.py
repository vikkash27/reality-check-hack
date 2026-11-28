"""One narrow PhysX replay of native gripper geometry with a dynamic fastener."""
import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import traceback
from time import monotonic

ROOT = Path("/tmp/rc-contact")


def emit(event, **fields):
    print("CONTACT " + json.dumps(dict(event=event, **fields)), flush=True)


def main():
    started = monotonic()
    emit("device", identity=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"], text=True).strip())
    from isaacsim import SimulationApp
    kit = SimulationApp({"headless": True, "multi_gpu": False,
                         "extra_args": ["--/app/telemetry/enabled=false"]})
    emit("ready", startup_s=monotonic()-started)
    try:
        import numpy as np
        import omni.usd
        from pxr import PhysxSchema, UsdPhysics
        from omni.physx import get_physx_simulation_interface
        import omni.physics.tensors as tensors

        trace = json.loads((ROOT / "trace.json").read_text())
        dt = trace["timestep_s"]
        stage_context = omni.usd.get_context()
        stage_context.open_stage(str(ROOT / "contact.usdc"))
        for _ in range(5):
            kit.update()
        stage = stage_context.get_stage()
        stage.SetStartTimeCode(0.)
        stage.SetEndTimeCode(10000.)
        lab = importlib.util.find_spec("isaaclab")
        emit("qualification", isaac_lab_available=lab is not None,
             isaac_lab_path=str(lab.origin) if lab else None,
             articulation_roots=sum(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in stage.Traverse()),
             source_joints=trace["joint_count"], source_equalities=trace["equality_count"],
             interpretation="Prescribed UR12e/2F-140 body trajectories, dynamic fastener, PhysX contact")
        scene = stage.GetPrimAtPath("/World/Physics")
        physics = PhysxSchema.PhysxSceneAPI.Apply(scene)
        physics.CreateTimeStepsPerSecondAttr(round(1/dt))
        physics.CreateEnableGPUDynamicsAttr(False)
        physics.CreateSolverTypeAttr("TGS")
        for path in [trace["target_path"], *trace["pad_paths"]]:
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                collision.CreateContactOffsetAttr(.001)
                collision.CreateRestOffsetAttr(0.)
        # Use the documented standalone PhysX path with this stage's explicit ID.
        # No timeline or default-stage lookup is involved in this contact probe.
        stage_id = stage_context.get_stage_id()
        simulation = get_physx_simulation_interface()
        attached = simulation.attach_stage(stage_id)
        emit("stage_attached", stage_id=stage_id, attached=attached,
             tensors_api=str(inspect.signature(tensors.create_simulation_view)))
        view = tensors.create_simulation_view("numpy", stage_id=stage_id)
        moving = [view.create_rigid_body_view(path) for path in trace["moving_body_paths"]]
        target = view.create_rigid_body_view(trace["target_path"])
        contacts = [view.create_rigid_contact_view([path], [[trace["target_path"]]], max_contact_data_count=128)
                    for path in trace["pad_paths"]]
        rows = []
        for index, native in enumerate(trace["frames"]):
            for body, xyz, quat in zip(moving, native["body_xyz"], native["body_quat"]):
                transform = np.array([[*xyz, quat[1], quat[2], quat[3], quat[0]]], dtype=np.float32)
                body.set_kinematic_targets(transform, np.array([0], dtype=np.uint32))
            simulation.simulate(dt, index*dt)
            simulation.fetch_results()
            transform = target.get_transforms()[0].copy()
            forces = [float(np.linalg.norm(contact.get_contact_force_matrix(dt=dt))) for contact in contacts]
            rows.append(dict(phase=native["phase"], target_xyz=transform[:3].tolist(),
                             target_quat_xyzw=transform[3:].tolist(), pad_force_N=forces))
            if index % 100 == 0:
                emit("step", index=index, xyz=rows[-1]["target_xyz"], pad_force_N=forces)
        held = [row for row in rows if row["phase"] == "hold"]
        result = dict(seed=trace["seed"], frames=rows, training_eligible=False,
                      max_lift_mm=1000*(max(row["target_xyz"][2] for row in rows)-trace["initial"]["target_xyz"][2]),
                      bilateral_samples=sum(all(v > 1e-4 for v in row["pad_force_N"]) for row in rows),
                      peak_pad_force_N=np.max([row["pad_force_N"] for row in rows], axis=0).tolist(),
                      hold_z_drift_mm=1000*(held[-1]["target_xyz"][2]-held[0]["target_xyz"][2]) if held else None,
                      final_native_position_error_mm=1000*float(np.linalg.norm(np.array(rows[-1]["target_xyz"])-trace["frames"][-1]["target_xyz"])),
                      replay_elapsed_s=monotonic()-started,
                      isaac_lab_available=lab is not None,
                      limitations=trace["limitations"])
        (ROOT / "physx.json").write_text(json.dumps(result, indent=2)+"\n")
        emit("complete", **{key:value for key,value in result.items() if key != "frames"})
        simulation.detach_stage()
    except Exception as exc:
        emit("error", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        kit.close()


if __name__ == "__main__":
    main()
