"""Export aligned training windows and independently reproduce successful teacher traces."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rc_engine.tasks.tabletop import TableTask,TabletopEnv
from .collect import run


def windows(root):
    fit=json.loads((root/"weights-v1/fit.json").read_text())
    receipts=[]
    for entry in fit["records"]:
        if not entry["admitted"]:continue
        path=Path(entry["source"])
        case=json.loads(path.read_text())["case"]
        data=np.load(path.with_name("trajectory.npz"),allow_pickle=False)
        env=TabletopEnv(TableTask.from_pack(case["spec"]))
        try:
            env.configure_episode("three_view",1200,None)
            env.render=False
            raw=env.reset(case["seed"],options={"profile":"public","room":case["room"]})
            assert np.array_equal(raw.joint_pos,data["state"][0])
            frames=[]
            for phase in ("images","goal"):
                for view in ("wrist","left","right"):
                    with Image.open(path.parent/f"{phase}-{view}.jpg") as image:
                        frames.append(np.asarray(image.convert("RGB").resize((192,108))))
            output=path.with_name("first-success-window.npz")
            np.savez_compressed(output,images=np.stack(frames[:3]),goal_images=np.stack(frames[3:]),
                state=np.r_[raw.joint_pos,raw.gripper],action=data["action"][:16])
            meta=dict(instruction=case["spec"]["instructions"][0],proprio=dict(
                joint_pos=raw.joint_pos.tolist(),joint_vel=raw.joint_vel.tolist(),gripper=raw.gripper,
                ee_pos=raw.ee_pos.tolist(),ee_quat=raw.ee_quat.tolist()),source=str(path.parent.resolve()),
                seed=case["seed"],success=True,frame=0,camera_order=["wrist","left","right"],
                action_semantics="applied commanded-target increments in radians plus absolute gripper")
            output.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
            receipts.append(dict(seed=case["seed"],job=case["job"],window=str(output.resolve()),
                                 sha256=sha256(output.read_bytes()).hexdigest()))
        finally:env.close()
    (root/"first-success-windows.json").write_text(json.dumps(receipts,indent=2)+"\n")
    print("EXPORTED",len(receipts),flush=True)
    return [r for r in fit["records"] if r["admitted"]]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    root=args.root
    entries=windows(root)
    jobs=[(json.loads(Path(r["source"]).read_text())["case"],root/"source",root/"replay-v1",args.weights) for r in entries]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(run,jobs))
    receipts=[]
    for entry,new in zip(entries,results):
        before=np.load(Path(entry["source"]).with_name("trajectory.npz"),allow_pickle=False)
        after=np.load(root/"replay-v1"/str(entry["seed"])/"trajectory.npz",allow_pickle=False)
        for key in before.files:
            assert np.array_equal(before[key],after[key]),(entry["seed"],key)
        old=json.loads(Path(entry["source"]).read_text())
        assert old["initial"]==new["initial"] and old["success"]==new["success"] and old["score"]==new["score"]
        receipts.append(dict(seed=entry["seed"],steps=len(before["action"]),all_arrays_equal=True,
                             same_trace_bytes=entry["trace_sha256"]==new["trajectory_sha256"]))
    (root/"teacher-replay.json").write_text(json.dumps(dict(episodes=receipts,
        steps=sum(r["steps"] for r in receipts),all_exact=True),indent=2)+"\n")
    print("Exact teacher reproduction",len(receipts),sum(r["steps"] for r in receipts),flush=True)


if __name__=="__main__":main()
