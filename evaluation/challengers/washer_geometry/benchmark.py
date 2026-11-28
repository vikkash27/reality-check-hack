"""CPU-only native paired evaluation. All scene metadata stays outside the staged participant."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from data_pipeline.projectsim_transfer.probe import native_part
from data_pipeline.sim.engine import load,provenance
from data_pipeline.transfer_teacher.capture import pad_contacts,pad_geom_ids
from evaluation.challengers.fixture.benchmark import trial


def evaluate(args):
    eng=load(args.engine)
    from rc_engine.tasks import tabletop as tt
    sys.path.insert(0,str(args.policy.resolve()))
    os.environ["RC_WEIGHTS_DIR"]=str(args.weights.resolve())
    from fixture.policy import FixturePolicy
    src=json.loads((args.sources/"assets.json").read_text())["parts"]
    parts={s["sidecar"]["part"]["kind"]:native_part(s,args.sources,tt) for s in src}
    sidecars={s["sidecar"]["part"]["kind"]:s["sidecar"] for s in src}
    materials=json.loads((eng.dir/"rc_engine/assets/fasteners/manifest.json").read_text())["materials"]
    base=tt.TASKS["bolt_to_tray"]
    rows=[]
    for geometry,look in ([("public",None)] if args.panel=="public" else
                           [("mixed","brass")] if args.panel=="mixed" else
                           [(g,l) for g in ("participant","projectsim") for l in ("grey","brass")]):
        if args.panel=="public":
            env=eng.TabletopEnv(base)
        else:
            if args.panel=="mixed":
                spawns={"bolt": (.71,-.28), "washer": (.52,-.26)}
                bodies=tuple(tt.TaskPart(k,p,tt.Spawn(spawns[k],jitter=(0.,0.),yaw=.3,yaw_jitter=0.)) for k,p in parts.items())
                task=tt.TableTask(task_id="external_mixed_fasteners",instruction="Place the washer in the tray.",
                                  parts=bodies,goals=(tt.Goal("washer","tray"),),decoys=(tt.Decoy("bolt",("tray",)),),wire_id="1")
            else:
                task=replace(base.scenes[1],task_id="projectsim_transfer_tray",variants=(),clutter=base.clutter)
                if geometry=="projectsim":
                    task=replace(task,parts=(replace(task.parts[0],part=parts["washer"]),))
            env=eng.TabletopEnv(task)
            for obj in task.parts:
                kind=obj.name
                material=look if kind=="washer" else sidecars[kind]["material"]
                spec=tt.PART_LOOK if material=="grey" else materials[material]
                idx=env.model.material("mat_"+kind).id
                for dst,key in ((5,"rgba"),(6,"specular"),(7,"shininess")):
                    env._visual_defaults[dst][idx]=spec[key]
                if geometry in ("projectsim","mixed"):
                    for g in range(env.model.ngeom):
                        if env.model.geom(g).name.startswith("part_"+kind+"_hit_"):
                            env.model.geom_friction[g,0]=sidecars[kind]["sliding_friction"]
        try:
            native_step=env.step
            for seed in args.seeds:
                policy=FixturePolicy()
                policy.load()
                kind="bolt" if args.panel=="public" and seed%2==0 else "washer"
                metrics=dict(pad_steps=0,max_held_lift_m=0.,max_xy_motion_m=0.)
                initial=[]
                def monitored(action):
                    if not initial:
                        initial.append(env.part_pose(kind)[0].copy())
                    result=native_step(action)
                    xyz=env.part_pose(kind)[0]
                    metrics["max_xy_motion_m"]=max(metrics["max_xy_motion_m"],float(np.linalg.norm(xyz[:2]-initial[0][:2])))
                    if pad_contacts(env,{env.part_body[kind]:kind},pads):
                        metrics["pad_steps"]+=1
                        metrics["max_held_lift_m"]=max(metrics["max_held_lift_m"],float(xyz[2]-initial[0][2]))
                    return result
                # The pack switches models on reset for public variants. Pad names are invariant, but
                # resolve IDs on the actual first step after reset so model indexing is authoritative.
                pads=set()
                def step(action):
                    if not pads:
                        pads.update(pad_geom_ids(env.model))
                    return monitored(action)
                env.step=step
                row=trial(eng,env,policy,seed,1200)
                row["stage_trace"]=[[s["step"],s["stage"]] for s in row.pop("stages")]
                row.update(geometry=geometry,look=look,kind=kind,motion=metrics,
                           used_rim=bool(getattr(policy.baseline.executor,"use_chromatic_rim",False)))
                rows.append(row)
                print(geometry,look,seed,row["success"],round(row["score"],3),row["used_rim"],metrics,flush=True)
        finally:
            env.close()
    report=dict(runtime=provenance(eng), candidate_sources={str(p.relative_to(args.policy)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.policy.rglob("*.py"))},
                calibration={str(p.relative_to(args.weights)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.weights.rglob("*")) if p.is_file()},
                panel=args.panel,runs=rows)
    args.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("sources","policy","weights","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--engine",type=Path)
    p.add_argument("--panel",choices=("matrix","external","mixed","public"),required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output file")
    evaluate(args)
