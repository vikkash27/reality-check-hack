"""Native matched tray trials. Privileged contact and goal labels are evaluator-only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from data_pipeline.sim import engine
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE
from evaluation.challengers.bolt_transport.export import export

DEV = tuple(range(200,216,2))
FRESH = tuple(range(216,248,2))


def trial(eng,env,policy,seed):
    env.render=True
    env.configure_episode("three_view",1200,None)
    obs=env.reset(seed,options={"profile":"public"})
    initial=env.state_hash()
    part=env.task.goals[0].part
    pos,rot=env.part_pose(part)
    initial_position=pos.copy()
    pitch_z=float(rot[2,0])
    initial_pose="standing" if abs(pitch_z)>.98 else "leaning" if abs(pitch_z)>.35 else "lying"
    digest=hashlib.sha256()
    stages=[]
    max_z=pos[2]
    contact=False
    first_lift=None
    seconds=0.
    release_point=None
    release_start=None
    release_opened=False
    release_drift=None
    true_grasp=False
    last_opening=1.
    while True:
        t=env.step_count
        o=dict(eng.schema.encode_obs(env.spec,t,obs,90),episode_id=f"tray-{seed}")
        tic=time.perf_counter()
        wire=policy.act(o)
        seconds+=time.perf_counter()-tic
        digest.update(json.dumps(wire,sort_keys=True,separators=(",",":")).encode())
        dispatch=getattr(policy,"baseline",policy)
        executor=getattr(dispatch,"executor",dispatch)
        impl=getattr(executor,"active",executor)
        stage=impl.stage
        if not stages or stages[-1]["stage"]!=stage:
            p,r=env.part_pose(part)
            stages.append(dict(step=t,stage=stage,part_xyz=p.tolist(),axis=r[:,0].tolist(),
                               palm=o["proprio"]["ee_pos"],opening=o["proprio"]["gripper"],
                               target=getattr(impl,"target",None),heading=getattr(impl,"heading",None)))
        actions=eng.schema.parse_action(wire)
        for i,a in enumerate(actions):
            opening=wire["actions"][i]["gripper"]
            if opening>.8 and last_opening<=.2 and stage in {"release","retreat"}:
                release_point=env.part_pose(part)[0].copy()
                release_start=env.step_count
                release_drift=0.
            last_opening=opening
            env.render=i+1==len(actions)
            result=env.step(a)
            z=env.part_pose(part)[0][2]
            max_z=max(max_z,z)
            touching = part in env._contact_parts()
            contact |= touching
            true_grasp |= touching and opening<.2 and z-initial_position[2]>.055
            if release_point is not None:
                release_opened |= not touching
                xy=env.part_pose(part)[0][:2]
                release_drift=max(release_drift,float(((xy-release_point[:2])**2).sum()**.5))
            if first_lift is None and z-initial_position[2]>.055:first_lift=env.step_count
            if result.done:break
        if result.done:break
        obs=result.obs
    goal=env.evaluate().goals[0]
    return dict(seed=seed,room=env.episode.room,start_pose=initial_pose,start_axis_z=pitch_z,
                initial_state_hash=initial,action_sha256=digest.hexdigest(),success=bool(result.success),
                score=result.score,steps=env.step_count,policy_s=round(seconds,3),ever_contact=contact,
                first_lift_55mm=first_lift,max_height_gain_m=float(max_z-initial_position[2]),
                released=goal.released,at_rest=goal.at_rest,tray_pose_ok=goal.pose_ok,
                goal_met=goal.met,final_distance_m=goal.distance,stages=stages,
                held_target_55mm=true_grasp,release_step=release_start,observed_free_after_open=release_opened,
                release_target_xy_drift_max_m=release_drift,final_xyz=env.part_pose(part)[0].tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",action="store_true")
    p.add_argument("--fresh",action="store_true")
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():p.error("choose a fresh output path")
    eng=engine.load()
    with TemporaryDirectory() as temp:
        code=export(Path(temp)/"export")
        sys.path.insert(0,str(code))
        os.environ["RC_WEIGHTS_DIR"]=str(DEFAULT_RELEASE/"weights")
        if args.baseline:
            from hybrid.policy import HybridPolicy as Policy
        else:
            from bolt_transport.entrypoint import TransportPolicy as Policy
        paths=list(code.rglob("*.py"))
        out=dict(baseline=args.baseline,engine=engine.provenance(eng),
                 release_sha256={str(f.relative_to(code)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
                 candidate_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob("*.py")},
                 episodes=[])
        env=eng.TabletopEnv("bolt_to_tray")
        try:
            for s in args.seeds or (FRESH if args.fresh else DEV):
                policy=Policy();policy.load()
                row=trial(eng,env,policy,s)
                out["episodes"].append(row)
                args.out.parent.mkdir(parents=True,exist_ok=True)
                args.out.write_text(json.dumps(out,indent=2,default=lambda x:x.tolist())+"\n")
                print(s,row["room"],row["start_pose"],row["first_lift_55mm"],row["success"],round(row["score"],2),[x["stage"] for x in row["stages"]],flush=True)
        finally:
            env.close()
if __name__=="__main__":
    main()
