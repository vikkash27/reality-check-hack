"""Fit from replay-aligned successful training parents only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .model import Primitive
from .panel import JOBS,SPLITS


def train(dataset,output):
    selected=set()
    records=[]
    data={job:[] for job in JOBS}
    paths=list((dataset/"train").glob("*/episode.json"))+list((dataset/"pocket-train").glob("*/episode.json"))
    for path in paths:
        meta=json.loads(path.read_text())
        case=meta["case"]
        if case["split"]!="train" or not SPLITS["train"][0]<=case["seed"]<SPLITS["train"][0]+SPLITS["train"][1]:
            raise ValueError("Parent outside training split")
        if path.parent.parent.name=="train" and case["job"]=="nut-pocket": continue
        if case["seed"] in selected: raise ValueError("Repeated training parent")
        selected.add(case["seed"])
        trace=path.with_name("trajectory.npz")
        if sha256(trace.read_bytes()).hexdigest()!=meta["trajectory_sha256"]: raise ValueError("Changed trace")
        rec=dict(seed=case["seed"],job=case["job"],success=meta["success"],source=str(path),
                 trace_sha256=meta["trajectory_sha256"],admitted=False)
        records.append(rec)
        if not meta["success"] or not meta["feature_available"] or meta["stop"]: continue
        with np.load(trace,allow_pickle=False) as z:
            action,command,state,features=z["action"],z["command"],z["state"],z["features"]
            if command.shape!=(len(action)+1,6) or action.shape[1:]!=(7,) or state.shape!=command.shape:
                raise ValueError("Unaligned arrays")
            if not np.allclose(np.diff(command,axis=0),action[:,:6],atol=1e-12,rtol=0):
                raise ValueError("Action is not commanded-target difference")
            if not np.isfinite(action).all() or np.max(abs(action[:,:6]))>.050001 or np.any((action[:,6]<0)|(action[:,6]>1)):
                raise ValueError("Invalid teacher action")
            data[case["job"]].append((features,command,action))
            rec.update(admitted=True,steps=len(action))
    output.mkdir(parents=True,exist_ok=False)
    report=dict(records=records,models={},split="train",loss="Ridge on 64 command/gripper knots")
    for job,rows in data.items():
        if len(rows)<2:
            report["models"][job]=dict(status="insufficient successful parents",parents=len(rows))
            continue
        m=Primitive.fit(job,[r[0] for r in rows],[(r[1],r[2]) for r in rows])
        file=output/f"{job}.npz"
        m.save(file)
        loaded=Primitive.load(file)
        errors=[]
        for x,q,a in rows:
            pred=m.reference(x)
            assert np.array_equal(pred,loaded.reference(x))
            t=np.arange(len(q))/(len(q)-1)
            actual=np.column_stack([np.interp(np.linspace(0,1,64),t,q[:,j]) for j in range(6)])
            errors.append(float(np.mean(abs(pred[:,:6]-actual))))
        report["models"][job]=dict(status="fitted",parents=len(rows),duration=m.duration,
            weights_sha256=sha256(file.read_bytes()).hexdigest(),bytes=file.stat().st_size,
            train_reference_mae_rad=float(np.mean(errors)),inputs=len(m.mean),outputs=m.bias.size,
            parameters=m.coefficients.size+m.bias.size,aligned_actions=sum(len(r[2]) for r in rows))
    (output/"fit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["models"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    train(args.dataset,args.output)
