"""One phase-supervised, phase-balanced correction fitted on training data only."""
import argparse
from collections import Counter,defaultdict
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..v2.data import CONTEXTS,load,features,context


class Network(nn.Module):
    def __init__(self,inputs,phases):
        super().__init__()
        self.phase_one=nn.Linear(inputs,128)
        self.phase_out=nn.Linear(128,phases)
        self.action_one=nn.Linear(inputs+phases,128)
        self.action_two=nn.Linear(128,96)
        self.action_out=nn.Linear(96,42)
    def classify(self,x):return self.phase_out(F.relu(self.phase_one(x)))
    def actions(self,x,p):return self.action_out(F.relu(self.action_two(F.relu(self.action_one(torch.cat((x,p),1)))))).reshape(-1,6,7)


def main():
    p=argparse.ArgumentParser()
    for a in ('index','cache','ledger','fresh','output'):p.add_argument(a,type=Path)
    args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(9327)
    started=perf_counter()
    x,y,parents,receipts=load(args.index,args.cache,args.ledger)
    labels=[];task_labels=[]
    phase_sequences={};start_labels=defaultdict(set);edges=defaultdict(lambda:defaultdict(set))
    for r in receipts:
        m=json.loads((args.ledger/f"{r['seed']}.json").read_text())
        calls={c['frame']:c['phase'] for c in m['calls']}
        with np.load(args.cache/f"{r['seed']}.npz",allow_pickle=False) as z:
            seq=[calls[int(t)] for t in z['frame']]
        labels.extend(seq);task_labels.extend([r['context']]*len(seq));phase_sequences[r['seed']]=(r['context'],seq)
    additions=json.loads((args.fresh/'index.json').read_text())
    for r in additions:
        seed=r['seed']
        with np.load(args.fresh/f'{seed}.npz',allow_pickle=False) as z:
            frame=z['frame'];task=context(str(z['instruction']));n=len(frame)
            xf=features(z['images'],z['state'],frame,np.full(n,CONTEXTS.index(task)))
            x=np.concatenate((x,xf));y=np.concatenate((y,z['action']));parents=np.r_[parents,np.full(n,seed)]
        old=json.loads((args.fresh.parent.parent/'weights-v1/fit.json').read_text())
        source=next(e['source'] for e in old['records'] if e['seed']==seed)
        with np.load(Path(source).with_name('trajectory.npz'),allow_pickle=False) as original:
            seq=[str(original['phase'][int(t)]) for t in frame]
        labels.extend(seq);task_labels.extend([task]*n);phase_sequences[seed]=(task,seq)
        receipts.append(dict(seed=seed,context=task,windows=n,action_rows=n*6,new_teacher=True))
    phases=sorted(set(labels));ids=np.array([phases.index(p) for p in labels])
    for task,seq in phase_sequences.values():
        start_labels[task].add(seq[0])
        for first,second in zip(seq,seq[1:]):edges[task][first].add(second)
    groups=Counter(zip(task_labels,labels))
    weights=np.asarray([1/np.sqrt(groups[pair]) for pair in zip(task_labels,labels)],np.float32)
    weights/=weights.mean()
    peak=np.max(abs(y[:,:,:6]),axis=2).ravel();peak=peak[peak>1e-8]
    cap=float(min(.012,np.median(peak)))
    tx=torch.from_numpy(x);ty=torch.from_numpy(y);tp=torch.from_numpy(ids);tw=torch.from_numpy(weights)
    model=Network(x.shape[1],len(phases));optimizer=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,60,eta_min=.00012)
    history=[]
    for epoch in range(1,61):
        total=0.
        for batch in torch.randperm(len(x)).split(256):
            logits=model.classify(tx[batch]);onehot=F.one_hot(tp[batch],len(phases)).float()
            actions=model.actions(tx[batch],onehot)
            joints=F.smooth_l1_loss(torch.tanh(actions[:,:,:6]),ty[batch,:,:6]/.05,reduction='none',beta=.1).mean((1,2))
            grip=F.binary_cross_entropy_with_logits(actions[:,:,6],ty[batch,:,6],reduction='none').mean(1)
            phase=F.cross_entropy(logits,tp[batch],reduction='none')
            loss=((joints+.10*grip+.18*phase)*tw[batch]).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();total+=float(loss.detach())
        scheduler.step();history.append(dict(epoch=epoch,loss=total/len(torch.arange(len(x)).split(256))))
        if epoch%10==0:print('EPOCH',json.dumps(history[-1]),flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    tensors={k.replace('.', '_').replace('_weight','_w').replace('_bias','_b'):v.detach().numpy() for k,v in model.state_dict().items()}
    np.savez_compressed(args.output/'phase_action_model.npz',**tensors)
    cfg=dict(format='reality-check-phase-feedback-v3',phases=phases,starts={k:sorted(v) for k,v in start_labels.items()},
        edges={k:{p:sorted(v) for p,v in graph.items()} for k,graph in edges.items()},joint_cap_rad=cap,
        trained_contexts=sorted(start_labels),phase_transition_probability_ratio=1.2,phase_transition_minimum=.4,
        seed=9327,parents=len(set(parents)),windows=len(x),action_rows=len(y)*6)
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    report=dict(config=cfg,history=history,train_parent_receipts=receipts,elapsed_s=perf_counter()-started,
        parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=sha256((args.output/'phase_action_model.npz').read_bytes()).hexdigest())
    (args.output/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FITTED',json.dumps({k:report[k] for k in ('elapsed_s','parameters','checkpoint_sha256')}),flush=True)


if __name__=='__main__':main()
