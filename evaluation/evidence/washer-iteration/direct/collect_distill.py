"""Collect actual applied actions from the frozen research actor on new training scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random

import cv2
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from actor import LearnedActor, poly


def collect(job):
    index, out, frozen = job
    seed = 49709200 + index
    rng = Random(seed)
    kind = ("washer_m33", "bolt_m30x100", "washer_m33", "washer_m33", "nut_m30")[index % 5]
    name = kind.split("_")[0]
    instruction = "Put the " + name + " in the tray."
    room = ("office","workshop","real_cell","industrial_bay")[index%4]
    spec = dict(task_id="direct_distill_train",kind="tabletop",visibility="public",instructions=[instruction],
                parts=[dict(id="part",part=kind,spawn=dict(xy=[rng.uniform(.62,.78),rng.uniform(-.33,-.20)],
                jitter=[.008,.008],pose="lying",yaw_deg=rng.uniform(-175,175)))],goals=[dict(part="part",seat="tray")])
    cv2.setNumThreads(1)
    os.environ["RC_WEIGHTS_DIR"] = str(frozen)
    actor = LearnedActor()
    actor.load()
    env = TabletopEnv(TableTask.from_pack(spec))
    try:
        env.configure_episode("three_view",1200,None)
        env.reset(seed,options=dict(profile="public",room=room))
        initial = env.state_hash()
        inputs, targets, tick = [], [], []
        total_act = 0.
        from time import perf_counter
        while env.step_count < 600:
            env.render = True
            wire = schema.encode_obs(env.spec,env.step_count,env._obs(),60)
            wire["episode_id"] = f"distill-{seed}"
            env.render = False
            previous = actor.command.copy() if actor.episode is not None else np.array(wire["proprio"]["joint_pos"])
            start = perf_counter()
            packet = actor.act(wire)
            total_act += perf_counter()-start
            head = (poly(actor.xy)@actor.a["joint"])[actor.mode]
            observed = np.r_[head[:6]-previous,head[6]]
            start_tick = env.step_count
            chunk = []
            for row in schema.parse_action(packet):
                before = env.target.copy()
                result = env.step(row)
                chunk.append(np.r_[env.target-before,row.gripper])
                if result.done:
                    break
            inputs.append(observed)
            targets.append(np.mean(chunk,axis=0))
            tick.append(start_tick)
            if result.done or total_act >= 60:
                break
        out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/f"{seed}.npz", error_grip=inputs, applied=targets,tick=tick,seed=seed,
                            initial=initial,room=room,instruction=instruction,success=result.success,
                            protective_stop=json.dumps(env.protective_stop),steps=env.step_count,
                            force=env.safety_peaks["tcp_force_n"],act_s=total_act)
        print(seed,name,room,result.success,env.step_count,env.protective_stop,flush=True)
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("frozen",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=24);p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if os.environ.get("RC_SAFETY_STOP")!="enforce":
        raise ValueError("Protective stop required")
    if sha256((args.frozen/"model.npz").read_bytes()).hexdigest()!="d430b8fa594170dfb19e4a18110bc684815f7a264d69ea84aaa4c1d1c0b1dfbb":
        raise ValueError("Unexpected teacher")
    if args.out.exists():
        raise FileExistsError(args.out)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(collect, [(i,args.out,args.frozen.resolve()) for i in range(args.count)]))
