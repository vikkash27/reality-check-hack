"""Score the frozen physical close/lift/hold/release protocol at its physics timestep."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def metrics(frames, initial, dt):
    xyz = np.array([r["xyz"] for r in frames])
    normal = np.array([r["pad_normal_N"] for r in frames])
    centers = np.array([r["pad_xyz"] for r in frames]).mean(axis=1)
    phase = np.array([r["phase"] for r in frames])
    q = np.array([r["q"] for r in frames])
    height = 1000 * (xyz[:,2] - initial[2])
    bilateral = normal.min(axis=1) > .001
    hold = phase == "hold"
    released = bool(not bilateral[-1] and normal[-1].max() <= .001 and abs(height[-1]) < 3)
    retained = bool(bilateral[hold].all() and height[hold].min() >= 35)
    slip = (xyz-centers)[hold]
    return dict(steps=len(frames), seconds=len(frames)*dt, arm_range_deg=np.degrees(np.ptp(q[:,:6],axis=0)).tolist(),
                fingers_range_deg=np.degrees(np.ptp(q[:,[6,10]],axis=0)).tolist(),
                peak_lift_mm=float(height.max()), min_hold_lift_mm=float(height[hold].min()),
                phased_bilateral={p:dict(samples=int(np.sum(phase==p)),bilateral=int(bilateral[phase==p].sum()))
                                  for p in ("close","lift","hold","release")},
                retained_35mm_entire_hold=retained, released_to_table=released,
                close_lift_hold_release_pass=bool(retained and released), hold_s=float(hold.sum()*dt),
                hold_slip_relative_to_pad_midpoint_mm=float(1000*np.linalg.norm(slip-slip[0],axis=1).max()),
                peak_pad_normal_N=normal.max(axis=0).tolist(),
                final_displacement_mm=(1000*(xyz[-1] - initial)).tolist(),
                hold_mean_normal_N=normal[hold].mean(axis=0).tolist())


def compare(pack, run):
    frozen = read(pack/"cases.json")
    lab = read(run/"result.json")
    remote = read(run/"run.json")
    result = dict(status="completed", input_pack_sha256=sha(pack/"manifest.json"),native_runtime=frozen["runtime"],
                  lab_runtime={k:v for k,v in lab.items() if k!="cases"},
                  receipt=remote, usage=read(run/"usage.json") if (run/"usage.json").is_file() else None,
                  catalog_revision=frozen["catalog_revision"], attribution=frozen["attribution"],
                  native_trace_sha256=sha(pack/"cases.json"), lab_trace_sha256=sha(run/"result.json"),
                  split="development_diagnostic_only", action_training_windows=0,
                  pass_gate="Both target-pad normal readings above 0.001 N and >=35 mm target elevation throughout the 1.25s hold, followed by both readings <=0.001 N and final height within 3 mm of the initial rest height.",
                  lab_safety="Arm force limits and opt-in self-collision exclusion; organiser protective stop unavailable in PhysX",
                  limitations=["Privileged diagnostic controller. No visual policy or seat-placement attempt in this protocol.",
                               "Lab approximates native split tendon using two half-force drives and mimic coupling; spherical closure is an external constraint.",
                               "PhysX and MuJoCo use different friction, compliance and solver models.",
                               "Lab target-force readings are the magnitude of aggregate normal vectors on contact-reporting follower links; native readings sum normal impulses on the pad box only.",
                               "Lab fixture and decoy omitted from the local close/lift volume; full practice scores are native only.",
                               "No bore insertion test: native M24 contact is a convex mesh hull. Washer contact uses a segmented ring."],
                  rows=[])
    by_seed={c["seed"]:c["frames"] for c in lab["cases"]}
    overlay = {r["seed"]:r for r in lab.get("preaction_overlay",[])}
    for c in frozen["cases"]:
        nf,lf=c["frames"],by_seed[c["seed"]]
        if len(nf)!=len(lf) or [r["phase"] for r in nf]!=[r["phase"] for r in lf]:
            raise ValueError("Unmatched stage or length")
        native,isaac=(metrics(frames,c["initial_xyz"],frozen["dt"]) for frames in (nf,lf))
        first_pad_error = 1000*np.linalg.norm(np.array(lf[0]["pad_xyz"])-nf[0]["pad_xyz"],axis=1)
        lab_overlay = overlay.get(c["seed"],{})
        lab_overlay["post_first_step_pad_error_vs_native_mm"] = first_pad_error.tolist()
        lab_overlay["physics_comparable_at_reset"] = bool(lab_overlay.get("passes_2mm") and max(first_pad_error) < 2.)
        isaac["interpretable_grasp_trial"] = lab_overlay["physics_comparable_at_reset"]
        isaac["qualified_grasp_pass"] = bool(isaac["interpretable_grasp_trial"] and isaac["close_lift_hold_release_pass"])
        native.update(practice_score=c["native_score"],practice_success=c["native_task_success"],stop=c["native_stop"],
                      decoys_clear=c["native_decoys_clear"],safety_peaks=c["native_safety_peaks"])
        result["rows"].append(dict(seed=c["seed"], reset_hash=c["reset_hash"],asset=c["name"],
                     mesh_sha256=c["source"]["sha256"],dimensions=c["source"]["dimensions"],mass_g=1000*c["mass_kg"],
                     initial_xyz_m=c["initial_xyz"],spawn_yaw_deg=c["yaw_deg"],commanded_lateral_offset_mm=1000*c["lateral_offset_m"],
                     active_colliders=c["active_colliders"], native=native,isaac_lab=isaac,
                     start_overlay=lab_overlay, peak_lift_difference_mm=isaac["peak_lift_mm"]-native["peak_lift_mm"],
                     training_eligible=False))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("pack","run","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    with args.out.open("x") as f:
        json.dump(compare(args.pack,args.run),f,indent=2,allow_nan=False)
        f.write("\n")
