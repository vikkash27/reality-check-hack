"""Evaluate instruction-switched tray selection with both upstream parts in one scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from data_pipeline.sim.engine import load,provenance
from evaluation.challengers.fixture.benchmark import trial
from .probe import CameraCapture,native_part


class ResetCapture(CameraCapture):
    def act(self, packet):
        if packet["step"] == 0:
            self.views = {role:hashlib.sha256(packet["images"][role].encode()).hexdigest()
                          for role in ("wrist","left","right")}
            self.goals = {role:hashlib.sha256(packet["goal"][role].encode()).hexdigest()
                          for role in ("wrist","left","right")}
            self.proprio=packet["proprio"]
        return super().act(packet)


def run(args):
    eng=load(args.engine)
    from rc_engine.tasks import tabletop as tt
    report_src=json.loads((args.calibration_runs/"results.json").read_text())
    for name,h in report_src["policy_sources"].items():
        if hashlib.sha256((args.policy/name).read_bytes()).hexdigest()!=h:
            raise ValueError(f"Incorrect policy: {name}")
    sys.path.insert(0,str(args.policy.resolve()))
    os.environ["RC_WEIGHTS_DIR"]=str(args.weights.resolve())
    from fixture.policy import FixturePolicy
    parts=json.loads((args.sources/"assets.json").read_text())["parts"]
    look=json.loads((eng.dir/"rc_engine/assets/fasteners/manifest.json").read_text())["materials"]
    spawns={"bolt": (.71,-.28), "washer": (.52,-.26)}
    bodies=[]
    for src in parts:
        asset=native_part(src,args.sources,tt)
        bodies.append(tt.TaskPart(asset.shape,asset,tt.Spawn(spawns[asset.shape],jitter=(0.,0.),yaw=0.3,yaw_jitter=0.)))
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for target,decoy in (("bolt","washer"),("washer","bolt")):
        present = [b for b in bodies if not args.solo or b.name==target]
        sentence=f"Place the {target} in the tray."
        task=tt.TableTask(task_id="external_mixed_fasteners",instruction=sentence,parts=tuple(present),
                          goals=(tt.Goal(target,"tray"),),decoys=() if args.solo else (tt.Decoy(decoy,("tray",)),),wire_id="1")
        env=eng.TabletopEnv(task)
        try:
            for src in parts:
                kind=src["sidecar"]["part"]["kind"]
                if args.solo and kind != target:
                    continue
                mat=look[src["sidecar"]["material"]]
                mid=env.model.material("mat_"+kind).id
                env._visual_defaults[5][mid]=mat["rgba"]
                env._visual_defaults[6][mid]=mat["specular"]
                env._visual_defaults[7][mid]=mat["shininess"]
                for geom in range(env.model.ngeom):
                    if env.model.geom(geom).name.startswith("part_"+kind+"_hit_"):
                        env.model.geom_friction[geom,0]=src["sidecar"]["sliding_friction"]
            seed=93100
            policy=FixturePolicy()
            policy.load()
            cap=ResetCapture(policy,args.out/(target+".jpg"),env,target)
            row=trial(eng,env,cap,seed,1200)
            row["stage_trace"]=[[s["step"],s["stage"]] for s in row.pop("stages")]
            row.update(target=target,decoy=None if args.solo else decoy,start_xyz_m=cap.start.tolist(),initial_current_sha256=cap.views,
                       goal_sha256=cap.goals,initial_proprio=cap.proprio,image=target+".jpg",
                       final_xyz_m={b.name:env.part_pose(b.name)[0].tolist() for b in present})
            rows.append(row)
            print(target,row["steps"],row["score"],row["success"],flush=True)
        finally:
            env.close()
    equal={key:rows[0][key]==rows[1][key] for key in ("initial_current_sha256","initial_proprio","initial_state_hash")}
    (args.out/"mixed.json").write_text(json.dumps(dict(split="external_probe_only",solo=args.solo,runtime=provenance(eng),
          matching_reset=equal,goals_differ={k:rows[0]["goal_sha256"][k]!=rows[1]["goal_sha256"][k] for k in cap.goals},
          paired_run_source_sha256=hashlib.sha256((args.calibration_runs/"results.json").read_bytes()).hexdigest(),runs=rows),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("calibration-runs","sources","policy","weights","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--solo",action="store_true",help="Post-hoc distractor removal control at the same fixed spawn")
    p.add_argument("--engine",type=Path)
    run(p.parse_args())
