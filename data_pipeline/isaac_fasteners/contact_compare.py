"""Compare measured native/PhysX contact traces without producing action labels."""
import argparse
import json
from pathlib import Path

import numpy as np


def metrics(native, frames):
    held = [(reference, row) for reference, row in zip(native["frames"], frames)
            if reference["phase"] == "hold"]
    local = [np.asarray(reference["tcp_matrix"]).T @ (np.asarray(row["target_xyz"]) - reference["tcp_xyz"])
             for reference, row in held]
    start_z = native["initial"]["target_xyz"][2]
    force = np.asarray([row["pad_force_N"] for row in frames])
    final_lift = 1000*(frames[-1]["target_xyz"][2] - start_z)
    return dict(samples=len(frames), simulated_seconds=len(frames)*native["timestep_s"],
                bilateral_samples=int(np.all(force > 1e-4, axis=1).sum()),
                peak_pad_force_N=force.max(axis=0).tolist(),
                maximum_lift_mm=1000*(max(row["target_xyz"][2] for row in frames)-start_z),
                final_lift_mm=final_lift,
                hold_duration_s=len(held)*native["timestep_s"],
                hold_bilateral_samples=sum(all(value > 1e-4 for value in row["pad_force_N"]) for _,row in held),
                hold_relative_slip_mm=1000*float(np.linalg.norm(local[-1]-local[0])) if local else None,
                hold_maximum_relative_slip_mm=1000*max(float(np.linalg.norm(p-local[0])) for p in local) if local else None,
                retained_above_50mm=bool(final_lift > 50.))


def compare(native_path, run_directory, output):
    native = json.loads(native_path.read_text())
    run = json.loads((run_directory / "run.json").read_text())
    if "estimated_sandbox_compute_usd" in run:
        run["queue_inclusive_wall_time_rate_estimate_usd"] = run.pop("estimated_sandbox_compute_usd")
    usage_path = run_directory / "usage.json"
    if usage_path.exists():
        run["provider_usage"] = json.loads(usage_path.read_text())
    report = dict(seed=native["seed"], independent_layouts=1, split="heldout_contact_diagnostic",
                  engine=native["engine"], native=metrics(native, native["frames"]),
                  target_mass_g=native["target_mass_g"],
                  native_task_score=native["native_score"], native_task_success=native["native_success"],
                  training_eligible=False, action_labels_accepted=0, run=run,
                  measurement_scope="Prescribed robot-body replay with a dynamic current-pack bolt",
                  force_definition=dict(native="Sum of individual pad-to-target contact wrench magnitudes",
                                        physx="Magnitude of net normal pad-to-target contact force matrix"),
                  limitations=native["limitations"])
    report["engine"].pop("engine_dir", None)
    physx = run_directory / "physx.json"
    if physx.exists():
        record = json.loads(physx.read_text())
        if len(record["frames"]) != len(native["frames"]) or record["seed"] != native["seed"]:
            raise ValueError("PhysX trace does not match native protocol")
        report["physx"] = metrics(native, record["frames"])
        report["final_position_error_mm"] = record["final_native_position_error_mm"]
        report["isaac_lab_available"] = record["isaac_lab_available"]
        report["status"] = "measured_contact_probe"
        if "simulation_context" in record:
            report["framework_simulation_context"] = record["simulation_context"]
            report["physics_device"] = "cpu"
            report["status"] = "measured_lab_retention"
            report["physx"]["pad_force_telemetry_validated"] = False
            report["physx"]["force_observation_note"] = (
                "Raw pad-force view returned zero throughout; pad-contact absence and force parity are unverified"
            )
    else:
        report["status"] = "runtime_probe_failed"
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k in {"native", "physx", "status"}}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("native", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    compare(args.native, args.run, args.output)
