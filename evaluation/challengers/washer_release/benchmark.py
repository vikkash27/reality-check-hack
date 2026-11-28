"""Paired native washer release diagnostics. Only the public packet reaches the staged controller."""
import argparse
import base64
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image

from data_pipeline.projectsim_transfer.probe import native_part
from data_pipeline.sim.engine import load,provenance
from evaluation.challengers.fixture.benchmark import trial


PANELS={
    "dev":[(93001,None),(93003,None)],
    "fresh":[(93201,"workshop"),(93203,"office"),(93205,"industrial_bay"),(93207,"real_cell")],
    "regression":[(3,None),(1,None),(93005,None),(93007,None)],
    "brass":[(93001,None),(93003,None)],
    "m30grey":[(93001,None),(93003,None)],
}


class Journal:
    def __init__(self,policy,env,capture_dir):
        self.policy,self.env,self.dir=policy,env,capture_dir
        self.rows=[]
        self.object_start=None

    def act(self,packet):
        phase=self.policy.diagnostics()["stage"] if self.rows else "detect"
        action=self.policy.act(packet)
        stage=self.policy.diagnostics()["stage"]
        env=self.env
        xyz=env.part_pose("washer")[0]
        if self.object_start is None:
            self.object_start=xyz.copy()
        ee=np.array(packet["proprio"]["ee_pos"])
        executor=self.policy.baseline.executor
        row=dict(step=packet["step"],stage=stage,prior_stage=phase,
            object_xyz=xyz.tolist(),palm=ee.tolist(),gripper=packet["proprio"]["gripper"],
            tray_estimate=getattr(executor,"tray",None),native_tray=env.seats["tray"].xy,
            hold=env.hold,room=env.episode.room,
            local_correction=getattr(executor,"release_delta",None))
        for k in ("tray_estimate","native_tray","local_correction"):
            if row[k] is not None: row[k]=list(map(float,row[k]))
        self.rows.append(row)
        if self.dir and stage in {"transfer","release","open","retreat","finished"}:
            for role in ("wrist","left","right"):
                (self.dir/f'{packet["step"]:04}-{role}.jpg').write_bytes(base64.b64decode(packet["images"][role]))
            (self.dir/f'{packet["step"]:04}-pose.json').write_text(json.dumps(packet["proprio"]))
        return action

    def diagnostics(self):
        return self.policy.diagnostics()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("weights","policy","out","sources"):
        p.add_argument("--"+name, type=Path,required=True)
    p.add_argument("--panel",choices=PANELS,required=True)
    p.add_argument("--frames",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    eng=load()
    from rc_engine.tasks import tabletop as tt
    sys.path.insert(0,str(a.policy.resolve()))
    os.environ["RC_WEIGHTS_DIR"]=str(a.weights.resolve())
    from fixture.policy import FixturePolicy
    results=[]
    for seed,room in PANELS[a.panel]:
        base=tt.TASKS["bolt_to_tray"]
        if seed<10:
            env=eng.TabletopEnv(base)
        else:
            task=replace(base.scenes[1],task_id="projectsim_transfer_tray",variants=(),clutter=base.clutter)
            if a.panel in ("m30grey","brass"):
                src=next(s for s in json.loads((a.sources/"assets.json").read_text())["parts"] if s["sidecar"]["part"]["kind"]=="washer")
                task=replace(task,parts=(replace(task.parts[0],part=native_part(src,a.sources,tt)),))
            env=eng.TabletopEnv(task)
        if a.panel in ("m30grey","brass"):
            materials=json.loads((eng.dir/"rc_engine/assets/fasteners/manifest.json").read_text())["materials"]
            mid=env.model.material("mat_washer").id
            for idx,key in ((5,"rgba"),(6,"specular"),(7,"shininess")):
                env._visual_defaults[idx][mid]=(tt.PART_LOOK if a.panel=="m30grey" else materials["brass"])[key]
            for g in range(env.model.ngeom):
                if env.model.geom(g).name.startswith("part_washer_hit_"):
                    env.model.geom_friction[g,0]=src["sidecar"]["sliding_friction"]
        if room:
            reset=env.reset
            env.reset=lambda seed,options:reset(seed,options=dict(options,room=room))
        folder=a.out/str(seed)
        if a.frames: folder.mkdir()
        try:
            policy=FixturePolicy()
            policy.load()
            probe=Journal(policy,env,folder if a.frames else None)
            row=trial(eng,env,probe,seed,1200)
            if a.frames:
                env.render=True
                observed=env._obs()
                for role,frame in observed.images.items():
                    Image.fromarray(frame).save(folder/f"terminal-{role}.jpg",quality=92)
            row["stage_trace"]=[[s["step"],s["stage"]] for s in row.pop("stages")]
            row.update(room=env.episode.room,journal=f"{seed}.json",seed=seed,final_xyz=env.part_pose("washer")[0].tolist())
            (a.out/row["journal"]).write_text(json.dumps(probe.rows))
            results.append(row)
            print(seed,row["room"],row["success"],round(row["score"],3),flush=True)
        finally:
            env.close()
    (a.out/"result.json").write_text(json.dumps(dict(runs=results,runtime=provenance(eng),source_hashes={str(f.relative_to(a.policy)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.policy.rglob("*.py"))}),indent=2)+"\n")

if __name__=="__main__":
    main()
