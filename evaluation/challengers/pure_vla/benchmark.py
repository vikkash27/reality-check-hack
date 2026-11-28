"""Read-only, native development harness for the standalone direct action model."""

import argparse
import base64
from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from PIL import Image
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
VIEWS = ("wrist","left","right")
FORCE_GUARD_N = 150.
ONLY_TRAY = "Lift the threaded fastener and leave it resting inside the shallow receptacle."
FIXTURE = "Mate the small threaded piece with its round opening, then lower the hexagonal piece into the recess."
NEAR = "Carry the hexagonal ring closest to the receptacle into it."
FAR = "Carry the hexagonal ring furthest from the receptacle into it."


def part(name,asset,xy):
    return dict(id=name,part=asset,spawn=dict(xy=xy,jitter=[.008,.009],yaw_jitter_deg=24,pose="lying"))


def native_cases():
    twins = [part("near","nut_m30",[.856,-.098]),part("far","nut_m30",[.688,-.286]),
             part("ring","washer_m33",[.495,-.369])]
    twin = dict(task_id="direct_nut_probe",kind="tabletop",visibility="public",instructions=[NEAR],
                parts=twins,ordered=False,goals=[dict(part="near",seat="tray")],
                decoys=[dict(part=n,not_in=["tray"]) for n in ("far","ring")])
    alternative = {**twin,"goals":[dict(part="far",seat="tray")],
                   "decoys":[dict(part=n,not_in=["tray"]) for n in ("near","ring")]}
    washer = dict(task_id="direct_washer_probe",kind="tabletop",visibility="public",
        instructions=["Leave the thin disc with a hole inside the shallow container."],
        parts=[part("ring","washer_m33",[.675,-.276]),part("other","nut_m24",[.854,-.098])],
        ordered=False,goals=[dict(part="ring",seat="tray")],decoys=[dict(part="other",not_in=["tray"])])
    fixed_bolt = dict(task_id="direct_bolt_probe",kind="tabletop",visibility="public",
        instructions=[ONLY_TRAY],parts=[part("bolt","bolt_m16x50",[.705,-.242]),
        part("ring","washer_m33",[.498,-.356])],ordered=False,
        goals=[dict(part="bolt",seat="tray")],decoys=[dict(part="ring",not_in=["tray"])])
    return (
        (7688101,"industrial_bay","bolt_to_tray",ONLY_TRAY,None),
        (7688102,"real_cell","bolt_and_nut_to_fixture",FIXTURE,None),
        (7688103,"workshop",twin,NEAR,alternative),
        (7688104,"office",washer,washer["instructions"][0],None),
        (7688105,"industrial_bay",fixed_bolt,ONLY_TRAY,None),
    )


def reset(task, seed, room):
    env = TabletopEnv(task if isinstance(task,str) else TableTask.from_pack(task))
    env.configure_episode("three_view",1200,None)
    env.render = True
    env.reset(seed,options={"profile":"public","room":room})
    if env._room_switch.shown!=room:
        raise ValueError("Wrong room for the pinned panel")
    return env


def observe(env,text):
    env.render = True
    return schema.encode_obs(env.spec,env.step_count,env._obs(),90) | {"instruction":text}


@lru_cache(maxsize=64)
def rgb(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded,validate=True))) as source:
        photo=source.convert("RGB").resize((192,108),Image.Resampling.BILINEAR)
        return np.asarray(photo.resize((40,24),Image.Resampling.BILINEAR))


def run_action(policy,payload):
    images = np.ascontiguousarray(np.stack([rgb(payload[phase][view])
                                            for phase in ("images","goal") for view in VIEWS]))
    state = np.asarray([*payload["proprio"]["joint_pos"],payload["proprio"]["gripper"]],np.float32)
    values = np.asarray(policy.act(images,payload["instruction"],state),dtype=np.float32)
    if values.ndim!=2 or values.shape[1]!=7 or not 1<=len(values)<=16 or not np.isfinite(values).all():
        raise ValueError("Invalid direct network output")
    if np.max(np.abs(values[:,:6]))>.050001 or values[:,6].min()<0 or values[:,6].max()>1:
        raise ValueError("Direct network output exceeds event limits")
    return values


def pair_evidence(policy, env, payload, other, seed, room):
    alt = reset(other,seed,room)
    try:
        alternate = observe(alt,payload["instruction"])
        if (alt.state_hash()!=env.state_hash() or payload["images"]!=alternate["images"]
                or payload["proprio"]!=alternate["proprio"] or payload["goal"]==alternate["goal"]):
            raise ValueError("Goal contrast must change goal pixels only")
        actual = run_action(policy,payload)
        goal_pair = run_action(policy,{**payload,"goal":alternate["goal"]})
        alternate_text = FAR if payload["instruction"] == NEAR else NEAR
        text_pair = run_action(policy,{**payload,"instruction":alternate_text})
        return dict(reset_equal=True,different_goal_jpegs=sum(payload["goal"][v]!=alternate["goal"][v] for v in VIEWS),
                    goal_only_max_delta=float(np.max(np.abs(actual-goal_pair))),
                    text_only_max_delta=float(np.max(np.abs(actual-text_pair))),
                    original_action=actual.tolist(),goal_swap_action=goal_pair.tolist(),text_swap_action=text_pair.tolist())
    finally:
        alt.close()


def finger_contacts(env, targets):
    pads = {part:set() for part in targets}
    normals = np.empty(6)
    for i in range(env.data.ncon):
        contact = env.data.contact[i]
        for own,other in ((contact.geom1,contact.geom2),(contact.geom2,contact.geom1)):
            part = env._geom_part.get(int(own))
            if part not in pads:
                continue
            body = env.model.body(int(env.model.geom_bodyid[other])).name.lower()
            geom = env.model.geom(int(other)).name.lower()
            if not any(role in f"{body} {geom}" for role in ("pad","follower","finger")):
                continue
            mujoco.mj_contactForce(env.model,env.data,i,normals)
            for side in ("left","right"):
                if side in f"{body} {geom}" and normals[0]>0.0001:
                    pads[part].add(side)
    return pads



def contact_diagnostics(env):
    """Describe the largest active contact normals at the recorded stop."""
    readings=[]
    wrench=np.empty(6)
    for index in range(env.data.ncon):
        contact=env.data.contact[index]
        mujoco.mj_contactForce(env.model,env.data,index,wrench)
        if wrench[0]<=.001:
            continue
        geoms=(int(contact.geom1),int(contact.geom2))
        bodies=[env.model.body(int(env.model.geom_bodyid[g])).name for g in geoms]
        readings.append(dict(normal_n=float(wrench[0]),geom=[env.model.geom(g).name for g in geoms],
                             body=bodies,part=[env._geom_part.get(g) for g in geoms]))
    return sorted(readings,key=lambda row:row["normal_n"],reverse=True)[:8]


def simulate(policy, case, prefix):
    seed,room,task,text,other=case
    env=reset(task,seed,room)
    try:
        payload=observe(env,text)
        reset_hash=env.state_hash()
        rgb_digest=sha256(json.dumps(payload["images"],sort_keys=True).encode()).hexdigest()
        contrast=pair_evidence(policy,env,payload,other,seed,room) if other else None
        tracked={p.name:env.part_pose(p.name)[0].copy() for p in env.task.parts}
        goals={goal.part:goal.seat for goal in env.task.goals}
        for target in goals:
            if target not in tracked:
                raise ValueError("Expected physical target missing")
        first_contact, contacts = {}, {}
        peak_lift=dict.fromkeys(goals,0.)
        max_move=dict.fromkeys(tracked,0.)
        secure=dict.fromkeys(goals,0)
        transferred=set()
        moments=[]
        initiated=False
        applied=sha256()
        halt=None
        started=perf_counter()
        while True:
            began=perf_counter()
            values=run_action(policy,payload)[:prefix]
            moments.append(perf_counter()-began)
            if sum(moments)>=60:
                raise RuntimeError("Native act budget exceeded")
            initiated |= bool(np.max(np.abs(values[:,:6]))>1e-5)
            chunk=dict(type="action_chunk",actions=[dict(type="joint_delta",values=r[:6].tolist(),
                        gripper=float(r[6])) for r in values])
            for action in schema.parse_action(chunk):
                env.render=False
                before=env.target.copy()
                result=env.step(action)
                applied.update(np.asarray([*(env.target-before),action.gripper],dtype="<f8").tobytes())
                for name in env._contact_parts():
                    first_contact.setdefault(name,env.step_count)
                    contacts[name]=1+contacts.get(name,0)
                pads=finger_contacts(env,goals)
                for name,start in tracked.items():
                    xyz=env.part_pose(name)[0]
                    delta=xyz-start
                    max_move[name]=max(max_move[name],float(np.linalg.norm(delta)))
                    if name not in goals:
                        continue
                    peak_lift[name]=max(peak_lift[name],float(delta[2]))
                    if len(pads[name])==2 and delta[2]>=.035:
                        secure[name]+=1
                        if np.linalg.norm(delta[:2])>=.05:
                            transferred.add(name)
                if env.safety_peaks["tcp_force_n"]>=FORCE_GUARD_N:
                    halt={"evaluator_force_stop_n":float(env.safety_peaks["tcp_force_n"]),"step":env.step_count}
                if result.done or halt:
                    break
            if result.done or halt:
                break
            payload=observe(env,text)
        final=[dict(part=g.goal.part,seat=g.goal.seat,met=g.met,released=g.released,
                    at_rest=g.at_rest) for g in env.last_eval.goals]
        return dict(seed=seed,room=room,instruction=text,goals=goals,
            reset=dict(physics=reset_hash,images=rgb_digest),initiated=initiated,
            target_contact={part:first_contact.get(part) for part in goals},
            target_contact_steps={part:contacts.get(part,0) for part in goals},
            first_contact=first_contact,peak_lift_mm={k:1000*v for k,v in peak_lift.items()},
            bilateral_lift_ticks=secure,transferred=sorted(transferred),
            placed=bool(result.success and not halt),goal_status=final,score=result.score,
            stops=halt or env.protective_stop,peak_tcp_force_n=env.safety_peaks["tcp_force_n"],
            contact_at_stop=contact_diagnostics(env) if halt or env.protective_stop else [],
            wrong_object=[part for part,move in max_move.items() if part not in goals and move>.01],
            steps=env.step_count,calls=len(moments),native_act_s=sum(moments),
            act_p95_ms=float(np.percentile(moments,95)*1000),elapsed_s=perf_counter()-started,
            contrast=contrast,applied_sha256=applied.hexdigest())
    finally:
        env.close()


def main():
    from training.pure_vla.model import load_policy
    import torch

    parser=argparse.ArgumentParser()
    parser.add_argument("pack",type=Path)
    parser.add_argument("checkpoint",type=Path,nargs="+")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--case",type=int,action="append")
    parser.add_argument("--prefix",type=int,choices=range(1,17),default=6)
    parser.add_argument("--coherent-twin-swap",action="store_true")
    args=parser.parse_args()
    if os.environ.get("RC_SAFETY_STOP")!="enforce" or (args.pack/"PUBLISHED_FROM").read_text().strip()!=PACK:
        raise ValueError("Use the pinned engine and enforce protective stops")
    torch.set_num_threads(2)
    cases=[case for case in native_cases() if not args.case or case[0] in args.case]
    if not cases:
        parser.error("Select a declared development seed")
    result={}
    for checkpoint in args.checkpoint:
        policy=load_policy(str(checkpoint),"cpu")
        records=[]
        result[checkpoint.parent.name]=dict(sha256=sha256(checkpoint.read_bytes()).hexdigest(),cases=records)
        for case in cases:
            outcome=simulate(policy,case,args.prefix)
            records.append(outcome)
            print(checkpoint.parent.name,case[0],outcome["initiated"],outcome["target_contact"],
                  outcome["peak_lift_mm"],outcome["placed"],outcome["stops"],flush=True)
            seed,room,task,text,alternative=case
            if args.coherent_twin_swap and alternative:
                swapped_task = {**alternative,"instructions":[FAR]}
                reverse = simulate(policy,(seed,room,swapped_task,FAR,task),args.prefix)
                if reverse["reset"] != outcome["reset"]:
                    raise ValueError("Twin swap must preserve the initial proprioception and current RGB")
                result[checkpoint.parent.name]["coherent_twin_swap"] = reverse
                print(checkpoint.parent.name,seed,"far",reverse["target_contact"],reverse["placed"],flush=True)
            scratch=args.output.with_suffix(".tmp")
            scratch.write_text(json.dumps(dict(pack=PACK,prefix=args.prefix,results=result),indent=2,allow_nan=False)+"\n")
            scratch.replace(args.output)
    if len(result)>1:
        first,*rest=result.values()
        for other in rest:
            if [r["reset"] for r in other["cases"]]!=[r["reset"] for r in first["cases"]]:
                raise RuntimeError("Matched physical starts disagree")


if __name__=="__main__":
    main()
