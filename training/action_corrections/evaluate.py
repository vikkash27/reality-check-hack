"""Matched closed-loop native trials for the standalone learned policy."""
import argparse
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

from .model import LearnedPolicy
from .panel import cases,novel_cases,public_cases


def run(parameters):
    case,source,weights,model,out,mode=parameters
    sys.path.insert(0,str(source.resolve()))
    os.environ["RC_WEIGHTS_DIR"]=str(weights.resolve())
    from transfer_dispatch.policy import TransferDispatchPolicy
    cv2.setNumThreads(1)
    env=TabletopEnv(case["spec"] if isinstance(case["spec"],str) else TableTask.from_pack(case["spec"]))
    policy=TransferDispatchPolicy() if mode.startswith("adaptive") else LearnedPolicy(model,visual=mode!="no_rgb")
    if mode.startswith("adaptive"):policy.load()
    try:
        env.configure_episode("three_view",1200,None)
        env.render=True
        env.reset(case["seed"],options={"profile":"public","room":case["room"]})
        initial=env.state_hash()
        target_name=env.task.goals[0].part
        initial_pose=env.part_pose(target_name)[0].copy()
        peak_lift=0.
        motion=sha256()
        requested=sha256()
        latencies=[]
        clamps={}
        started=False
        first=None
        first_command=None
        state_hash=sha256()
        previous_stage=None
        transitions=[]
        while True:
            wire=schema.encode_obs(env.spec,env.step_count,env._obs(),90)
            obs={k:wire[k] for k in ("schema_version","step","instruction","images","goal","proprio")}
            obs["episode_id"]="anonymous"
            if mode in ("paraphrase","adaptive_paraphrase"):
                obs["instruction"]=case["candidate_instruction"] or obs["instruction"]
            if first is None:
                first={k:sha256(json.dumps(obs[k],sort_keys=True).encode()).hexdigest() for k in ("images","goal","proprio")}
            before=perf_counter()
            packet=policy.act(obs)
            latencies.append((perf_counter()-before)*1000)
            if sum(latencies)>60000:raise RuntimeError("60-second local act budget exceeded")
            diag=policy.diagnostics()
            if diag["stage"]!=previous_stage:
                transitions.append([env.step_count,diag["stage"]])
                previous_stage=diag["stage"]
            commands=schema.parse_action(packet)
            for action in commands:
                dq=np.asarray(action.values)
                started|=bool(np.max(abs(dq))>1e-7)
                env.render=False
                prior=env.target.copy()
                result=env.step(action)
                applied=np.r_[env.target-prior,action.gripper].astype("<f8")
                motion.update(applied.tobytes())
                requested.update(np.r_[dq,action.gripper].astype("<f8").tobytes())
                state_hash.update(env.state_hash().encode())
                if first_command is None:first_command=applied.tolist()
                peak_lift=max(peak_lift,float(env.part_pose(target_name)[0][2]-initial_pose[2]))
                for name,count in result.limits["speed_scaled"].items():clamps[name]=clamps.get(name,0)+count
                if result.done:break
            if result.done:break
            env.render=True
        goal=env.last_eval.goals[0]
        report=dict(mode=mode,seed=case["seed"],case=case,initial=initial,first=first,
            initiated=started,pickup=peak_lift>.06,peak_lift_mm=peak_lift*1000,
            success=bool(result.success),score=float(result.score),steps=env.step_count,
            released=goal.released,at_rest=goal.at_rest,pose_ok=goal.pose_ok,wrong_seat=goal.wrong_seat,
            stop=env.protective_stop,safety=env.safety_peaks,clamps=clamps,
            native_act_s=sum(latencies)/1000,native_p95_ms=float(np.percentile(latencies,95)),
            action_sha256=motion.hexdigest(),requested_sha256=requested.hexdigest(),states=state_hash.hexdigest(),
            first_command=first_command,final=diag,transitions=transitions)
        folder=out/mode
        folder.mkdir(parents=True,exist_ok=True)
        (folder/f"{case['seed']}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print(mode,case["seed"],case["job"],started,report["pickup"],report["success"],report["stop"],flush=True)
        return report
    finally:env.close()


def main():
    p=argparse.ArgumentParser()
    for arg in ("source","weights","model","out"):p.add_argument(arg,type=Path)
    p.add_argument("--split",choices=("train","dev","final","novel","public"),default="dev")
    p.add_argument("--modes",nargs="+",default=("adaptive","learned"))
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    rows=list(novel_cases() if args.split=="novel" else public_cases() if args.split=="public" else cases(args.split))
    jobs=[(case,args.source,args.weights,args.model,args.out,mode) for case in rows for mode in args.modes]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run,jobs))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/f"{args.split}-index.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":main()
