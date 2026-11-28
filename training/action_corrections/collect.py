"""Record actual commanded-target actions, only admitting successful trajectories."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask,TabletopEnv

from .features import extract
from .panel import PACK,cases


def run(args):
    case,source,root,weights=args
    sys.path.insert(0,str(source.resolve()))
    os.environ["RC_WEIGHTS_DIR"]=str(weights.resolve())
    from transfer_dispatch.policy import TransferDispatchPolicy
    cv2.setNumThreads(1)
    folder=root/str(case["seed"])
    folder.mkdir(parents=True,exist_ok=False)
    env=TabletopEnv(TableTask.from_pack(case["spec"]))
    try:
        env.configure_episode("three_view",1200,None)
        env.render=True
        env.reset(case["seed"],options={"profile":"public","room":case["room"]})
        policy=TransferDispatchPolicy()
        policy.load()
        state,command,action,phases,hashes=[env.data.qpos[:6].copy()],[env.target.copy()],[],[],[]
        initial=None
        elapsed=0.
        feature=None
        while True:
            wire=schema.encode_obs(env.spec,env.step_count,env._obs(),90)
            obs={k:wire[k] for k in ("schema_version","step","instruction","images","goal","proprio")}
            obs["episode_id"]="anonymous"
            if not env.step_count:
                initial=dict(physics=env.state_hash(),images={})
                for phase in ("images","goal"):
                    for view,blob in obs[phase].items():
                        blob=base64.b64decode(blob)
                        (folder/f"{phase}-{view}.jpg").write_bytes(blob)
                        initial["images"][f"{phase}-{view}"]=sha256(blob).hexdigest()
                try:
                    job,feature,visual=extract(obs)
                except ValueError as exc:
                    visual={"error":str(exc)}
            before=perf_counter()
            response=policy.act(obs)
            elapsed+=perf_counter()-before
            diag=policy.diagnostics()
            phase=diag["stage"]
            for i,cmd in enumerate(schema.parse_action(response)):
                previous=env.target.copy()
                env.render=False
                result=env.step(cmd)
                applied=np.r_[env.target-previous,cmd.gripper]
                action.append(applied)
                command.append(env.target.copy())
                state.append(env.data.qpos[:6].copy())
                phases.append(phase)
                hashes.append(env.state_hash())
                if result.done:
                    break
            if result.done:
                break
            env.render=True
        z=dict(case=case,initial=initial,visual=visual,success=bool(result.success),score=float(result.score),
               steps=env.step_count,stop=env.protective_stop,safety=env.safety_peaks,act_s=elapsed,
               phases=list(dict.fromkeys(phases)),feature_available=feature is not None,
               target_final=env.part_pose("part")[0].tolist(),final=policy.diagnostics())
        np.savez_compressed(folder/"trajectory.npz",state=np.asarray(state),command=np.asarray(command),
                action=np.asarray(action),phase=np.asarray(phases),hashes=np.asarray(hashes),
                features=np.asarray(feature) if feature is not None else np.zeros(0))
        z["trajectory_sha256"]=sha256((folder/"trajectory.npz").read_bytes()).hexdigest()
        (folder/"episode.json").write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
        print(case["seed"],case["job"],z["success"],z["steps"],z["phases"],flush=True)
        return z
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("split",choices=("train","dev","final"))
    p.add_argument("--limit",type=int)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--job")
    args=p.parse_args()
    jobs=list(cases(args.split))
    if args.job: jobs=[c for c in jobs if c["job"]==args.job]
    if args.limit: jobs=jobs[:args.limit]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,[(c,args.source,args.out,args.weights) for c in jobs]))
    (args.out/"index.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":main()
