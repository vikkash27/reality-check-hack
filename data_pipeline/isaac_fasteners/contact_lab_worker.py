"""Run the frozen contact protocol under Isaac Lab's SimulationContext."""
import argparse
import json
from pathlib import Path
import subprocess
import traceback

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics import PhysxCfg

ROOT = Path("/tmp/rc-contact")


def emit(event, **fields):
    print("CONTACT " + json.dumps(dict(event=event, **fields)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    args = parser.parse_args()
    trace = json.loads((ROOT / "trace.json").read_text())
    config = SimulationCfg(dt=trace["timestep_s"], device=args.device, physics=PhysxCfg())
    emit("lab_launch", simulation_context=SimulationContext.__module__,
         device=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip())
    with launch_simulation(config, args):
        try:
            import numpy as np
            import omni.physics.tensors as tensors
            import omni.usd
            from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

            sim = SimulationContext(config)
            stage = omni.usd.get_context().get_stage()
            source = Usd.Stage.Open(str(ROOT / "contact.usdc"))
            Sdf.CopySpec(source.GetRootLayer(), "/World", stage.GetRootLayer(), "/World")
            # Lab owns its physics scene and time step.
            stage.RemovePrim("/World/Physics")
            stage.SetStartTimeCode(0.)
            stage.SetEndTimeCode(10000.)
            for path in [trace["target_path"], *trace["pad_paths"]]:
                PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
            for prim in stage.Traverse():
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    collision.CreateContactOffsetAttr(.001)
                    collision.CreateRestOffsetAttr(0.)
            sim.reset()
            stage_id = omni.usd.get_context().get_stage_id()
            emit("lab_ready", simulation_context=type(sim).__module__, stage_id=stage_id,
                 articulation_roots=sum(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in stage.Traverse()))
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
                sim.step(render=False)
                transform = target.get_transforms()[0].copy()
                forces = [float(np.linalg.norm(contact.get_normal_contact_force_matrix(dt=trace["timestep_s"])))
                          for contact in contacts]
                rows.append(dict(phase=native["phase"], target_xyz=transform[:3].tolist(), pad_force_N=forces))
                if index % 100 == 0:
                    emit("step", index=index, target_xyz=rows[-1]["target_xyz"], pad_force_N=forces)
            record = dict(seed=trace["seed"], frames=rows, isaac_lab_available=True,
                          final_native_position_error_mm=1000*float(np.linalg.norm(np.array(rows[-1]["target_xyz"])-trace["frames"][-1]["target_xyz"])),
                          training_eligible=False, simulation_context=type(sim).__module__)
            (ROOT / "physx.json").write_text(json.dumps(record, indent=2)+"\n")
            emit("complete", **{key: value for key, value in record.items() if key != "frames"})
        except Exception as exc:
            emit("error", error=repr(exc), traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
