"""Fit fresh motor parameters from the original frozen selected train cache."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import CONTEXTS,INDEX_SHA,load,features,context


class Network(nn.Module):
    def __init__(self,inputs):
        super().__init__()
        self.one=nn.Linear(inputs,128)
        self.two=nn.Linear(128,96)
        self.out=nn.Linear(96,42)
    def forward(self,x):
        return self.out(F.relu(self.two(F.relu(self.one(x))))).reshape(-1,6,7)


def main():
    p=argparse.ArgumentParser()
    for name in ("index","cache","ledger","output"):p.add_argument(name,type=Path)
    p.add_argument("--epochs",type=int,default=45)
    p.add_argument("--device",default="cpu")
    p.add_argument("--extra",type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7219)
    start=perf_counter()
    x,y,parents,receipts=load(args.index,args.cache,args.ledger)
    if args.extra:
        additions=json.loads((args.extra/"index.json").read_text())
        more_x,more_y,more_parents=[],[],[]
        for row in additions:
            seed=row['seed']
            if seed in parents or not row['exact_reexecution']:raise ValueError("Invalid additional parent")
            path=args.extra/f"{seed}.npz"
            with np.load(path,allow_pickle=False) as z:
                action=z['action']
                frame=z['frame']
                if len(frame)!=row['windows'] or action.shape!=(len(frame),6,7):raise ValueError("Additional window mismatch")
                if len({int(t)+j for t in frame for j in range(6)})!=len(frame)*6:raise ValueError("Additional overlap")
                task=context(str(z['instruction']))
                if task not in CONTEXTS:raise ValueError("Additional context unavailable")
                more_x.append(features(z['images'],z['state'],frame,np.full(len(frame),CONTEXTS.index(task))))
                more_y.append(action)
                more_parents.extend([seed]*len(frame))
                receipts.append(dict(seed=seed,family='new-'+row['job'],context=task,windows=len(frame),
                    action_rows=len(frame)*6,cache_sha256=sha256(path.read_bytes()).hexdigest(),
                    trajectory_sha256=row['original_trace_sha256'],instruction=str(z['instruction']),new_teacher=True))
        x=np.concatenate((x,*more_x))
        y=np.concatenate((y,*more_y))
        parents=np.r_[parents,more_parents]
    print("LOADED",json.dumps(dict(parents=len(set(parents)),windows=len(x),action_rows=len(y)*6,inputs=x.shape[1])),flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    inputs=torch.from_numpy(x).to(args.device)
    labels=torch.from_numpy(y).to(args.device)
    model=Network(x.shape[1]).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00012)
    history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        total=0.
        order=torch.randperm(len(inputs),device=args.device)
        for indices in order.split(256):
            pred=model(inputs[indices])
            target=labels[indices]
            loss=F.smooth_l1_loss(torch.tanh(pred[:,:,:6]),target[:,:,:6]/.05,beta=.1)+.10*F.binary_cross_entropy_with_logits(pred[:,:,6],target[:,:,6])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total+=float(loss.detach().cpu())
        scheduler.step()
        record=dict(epoch=epoch,loss=total/len(order.split(256)))
        history.append(record)
        if epoch%5==0:print("EPOCH",json.dumps(record),flush=True)
    tensors={k.replace(".","_"):v.detach().cpu().numpy() for k,v in model.state_dict().items()}
    tensors={k.replace("_weight","_w").replace("_bias","_b"):v for k,v in tensors.items()}
    with (args.output/"action_model.npz").open("xb") as f:np.savez_compressed(f,**tensors)
    config=dict(format="reality-check-feedback-action-v2",index_sha256=INDEX_SHA,
        trained_contexts=sorted({r['context'] for r in receipts}),prefix=4,trained_chunk=6,
        policy_joint_cap_rad=.018,inputs=x.shape[1],parent_count=len(receipts),seed=7219)
    (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    report=dict(config=config,parent_receipts=receipts,history=history,elapsed_s=perf_counter()-start,
        parameter_count=sum(p.numel() for p in model.parameters()),device=args.device,
        counts=dict(Counter(r['family'] for r in receipts)),windows=len(x),action_rows=len(y)*6,
        checkpoint_sha256=sha256((args.output/"action_model.npz").read_bytes()).hexdigest())
    (args.output/"fit.json").write_text(json.dumps(report,indent=2)+"\n")
    from .model import FeedbackPolicy
    probe=FeedbackPolicy(args.output)
    with torch.inference_mode():
        expected=model(inputs[:8]).cpu().numpy()
    actual=probe.predict(x[:8])
    desired=np.concatenate((np.tanh(expected[:,:,:6])*.05,1/(1+np.exp(-expected[:,:,6:]))),axis=2)
    error=float(np.max(abs(actual-desired)))
    assert error<1e-5,error
    print("FITTED",json.dumps(dict(parents=len(receipts),windows=len(x),action_rows=len(y)*6,
        elapsed_s=report['elapsed_s'],numpy_parity_max_error=error,checkpoint=report['checkpoint_sha256'])),flush=True)


if __name__=="__main__":main()
