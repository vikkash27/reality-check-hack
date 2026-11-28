"""Full local HTTP episode against actual exported checkpoint, with native action parity."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter
from urllib.request import Request,urlopen

import cv2
import numpy as np
from rc_sdk.server import PolicyServer
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask,TabletopEnv
from ..panel import cases


def main():
    p=argparse.ArgumentParser()
    p.add_argument("export",type=Path)
    p.add_argument("result",type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1)
    os.environ["RC_WEIGHTS_DIR"]=str((args.export/"weights").resolve())
    sys.path.insert(0,str((args.export/"source").resolve()))
    from learned_feedback.participant import LearnedFeedbackPolicy
    start=perf_counter()
    policy=LearnedFeedbackPolicy()
    server=PolicyServer(0,policy)
    server.start_load()
    server._load_thread.join(60)
    if not server.ready.is_set():raise RuntimeError("Learned checkpoint load failed")
    startup=perf_counter()-start
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    case=next(c for c in cases("final") if c["seed"]==7793104)
    env=TabletopEnv(TableTask.from_pack(case["spec"]))
    cumulative=[]
    digest=sha256()
    try:
        env.configure_episode("three_view",1200,None)
        env.render=True
        env.reset(case["seed"],options={"profile":"public","room":case["room"]})
        initial=env.state_hash()
        while True:
            obs=schema.encode_obs(env.spec,env.step_count,env._obs(),90)|dict(episode_id="anonymous")
            data=json.dumps(obs).encode()
            request=Request(f"http://127.0.0.1:{server.server_port}/act",data=data,headers={"Content-Type":"application/json"})
            start=perf_counter()
            with urlopen(request,timeout=60-sum(cumulative)) as response:
                out=json.load(response)
                assert out["step"]==obs["step"] and out["episode_id"]==obs["episode_id"]
                assert response.headers["X-RC-Step"]==str(obs["step"])
            cumulative.append(perf_counter()-start)
            for cmd in schema.parse_action(out["action"]):
                env.render=False
                previous=env.target.copy()
                result=env.step(cmd)
                digest.update(np.r_[env.target-previous,cmd.gripper].astype("<f8").tobytes())
                if result.done:break
            if result.done:break
            env.render=True
        info=dict(seed=case["seed"],initial=initial,startup_s=startup,cumulative_http_act_s=sum(cumulative),
                  calls=len(cumulative),p95_ms=float(np.percentile(cumulative,95)*1000),
                  first_ms=cumulative[0]*1000,success=bool(result.success),score=float(result.score),
                  steps=env.step_count,stop=env.protective_stop,actions_sha256=digest.hexdigest())
        args.result.write_text(json.dumps(info,indent=2)+"\n")
        print(json.dumps(info))
    finally:
        env.close()
        server.shutdown()
        server.server_close()


if __name__=="__main__":main()
