"""Cross washer geometry/dynamics and appearance at the two original probe resets."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from data_pipeline.sim.engine import load, provenance
from data_pipeline.transfer_teacher.capture import pad_contacts,pad_geom_ids
from evaluation.challengers.fixture.benchmark import trial
from .probe import CameraCapture,SEEDS,native_part


def run(args):
    eng=load(args.engine)
    from rc_engine.tasks import tabletop as tt
    paired=json.loads((args.paired/"results.json").read_text())
    for name,h in paired["policy_sources"].items():
        if hashlib.sha256((args.policy/name).read_bytes()).hexdigest()!=h:
            raise ValueError("Policy mismatch")
    sys.path.insert(0,str(args.policy.resolve()))
    os.environ["RC_WEIGHTS_DIR"]=str(args.weights.resolve())
    from fixture.policy import FixturePolicy
    src=next(a for a in json.loads((args.sources/"assets.json").read_text())["parts"] if a["sidecar"]["part"]["kind"]=="washer")
    part=native_part(src,args.sources,tt)
    brass=json.loads((eng.dir/"rc_engine/assets/fasteners/manifest.json").read_text())["materials"]["brass"]
    base=tt.TASKS["bolt_to_tray"]
    original=base.scenes[1]
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for geometry in ("participant","projectsim"):
        for appearance,spec in (("grey",tt.PART_LOOK),("brass",brass)):
            task=replace(original,task_id="projectsim_transfer_tray",variants=(),clutter=base.clutter)
            if geometry=="projectsim":
                task=replace(task,parts=(replace(task.parts[0],part=part),))
            env=eng.TabletopEnv(task)
            try:
                mid=env.model.material("mat_washer").id
                env._visual_defaults[5][mid]=spec["rgba"]
                env._visual_defaults[6][mid]=spec["specular"]
                env._visual_defaults[7][mid]=spec["shininess"]
                geoms=[g for g in range(env.model.ngeom) if env.model.geom(g).name.startswith("part_washer_hit_")]
                if geometry=="projectsim":
                    env.model.geom_friction[geoms,0]=src["sidecar"]["sliding_friction"]
                pads=pad_geom_ids(env.model)
                bodies={env.part_body["washer"]:"washer"}
                native_step=env.step
                for seed in SEEDS["washer"]:
                    policy=FixturePolicy()
                    policy.load()
                    label=f"{geometry}-{appearance}-{seed}"
                    capture=CameraCapture(policy,args.out/(label+".jpg"),env,"washer")
                    metrics=dict(pad_contact_steps=0,first_pad_contact=None,max_lift_m=0.,max_lift_with_pad_m=0.,
                                 max_xy_displacement_m=0.,first_contact_lift_10mm=None)
                    def observed(action):
                        result=native_step(action)
                        xyz=env.part_pose("washer")[0]
                        lift=float(xyz[2]-capture.start[2])
                        travel=float(np.linalg.norm(xyz[:2]-capture.start[:2]))
                        metrics["max_xy_displacement_m"]=max(metrics["max_xy_displacement_m"],travel)
                        metrics["max_lift_m"]=max(metrics["max_lift_m"],lift)
                        if pad_contacts(env,bodies,pads):
                            metrics["pad_contact_steps"]+=1
                            if metrics["first_pad_contact"] is None:
                                metrics["first_pad_contact"]=env.step_count
                            metrics["max_lift_with_pad_m"]=max(metrics["max_lift_with_pad_m"],lift)
                            if lift>=0.010 and metrics["first_contact_lift_10mm"] is None:
                                metrics["first_contact_lift_10mm"]=env.step_count
                        return result
                    env.step=observed
                    row=trial(eng,env,capture,seed,1200)
                    row["stage_trace"]=[[x["step"],x["stage"]] for x in row.pop("stages")]
                    diag=next(r for r in paired["runs"] if r["seed"]==seed and r["variant"]==geometry)
                    is_diagonal=(geometry=="participant" and appearance=="grey") or (geometry=="projectsim" and appearance=="brass")
                    row.update(geometry=geometry,appearance=appearance,mass_kg=env.mass("washer"),
                               sliding_friction=env.model.geom_friction[geoms[0],0],rgba=env.model.mat_rgba[mid].tolist(),
                               motion=metrics,start_xyz_m=capture.start.tolist(),image=label+".jpg",
                               exactly_reproduces_original=all(row[k]==diag[k] for k in ("initial_state_hash","action_sha256","final","score","steps")) if is_diagonal else None)
                    if is_diagonal and not row["exactly_reproduces_original"]:
                        raise ValueError("Original diagonal differed")
                    rows.append(row)
                    print(label,row["success"],row["score"],metrics,flush=True)
            finally:
                env.close()
    for geometry in ("participant","projectsim"):
        for seed in SEEDS["washer"]:
            pair=[r for r in rows if r["geometry"]==geometry and r["seed"]==seed]
            if any(pair[0][k]!=pair[1][k] for k in ("initial_state_hash","mass_kg","sliding_friction","start_xyz_m","instruction")):
                raise ValueError("Initial physical control mismatch")
    (args.out/"ablation.json").write_text(json.dumps(dict(runtime=provenance(eng),reference_sha256=hashlib.sha256((args.paired/"results.json").read_bytes()).hexdigest(),runs=rows),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("sources","policy","weights","out","paired"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--engine",type=Path)
    run(p.parse_args())
