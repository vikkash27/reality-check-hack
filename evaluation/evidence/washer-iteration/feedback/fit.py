"""Fit an observation-conditioned residual to the wrist-only reset calibration."""
import argparse
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import torch
from torch import nn
from actor import wrist_basis
from vision import patches,points
from features import features


def main():
    p=argparse.ArgumentParser()
    for key in ('root','out'):p.add_argument(key,type=Path)
    args=p.parse_args()
    torch.manual_seed(691);torch.set_num_threads(3)
    a=dict(np.load(args.root/'v1/model.npz'));rng=np.random.default_rng(691)
    x=[];y=[];val=[];raw=[]
    for k,path in enumerate(sorted((args.root/'train').glob('*.npz'))):
        with np.load(path) as d:
            imgs=d['image'];states=d['state'];t=d['tick'];truth=np.r_[d['source_xyz'][:2],d['seat_xy']]
        reset=points(patches(imgs[0]),a)
        prior=np.array([wrist_basis(reset[0,j])@a['wrist_map'][j] for j in range(2)]).ravel()
        for i in range(0,len(imgs),3):
            uv=points(patches(imgs[i]),a) if i else reset
            for jitter in [0,.007,.018] if k%7!=0 else [0]:
                init=prior+rng.normal(0,jitter,4)
                x.append(features(uv,reset,init,states[i],t[i]))
                y.append((truth-init)*100)
                raw.append(init-truth)
                val.append(k%7==0)
    x=torch.from_numpy(np.stack(x));y=torch.from_numpy(np.float32(y));val=np.array(val)
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,4))
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    select=torch.from_numpy(np.flatnonzero(~val))
    best=float('inf')
    for i in range(1200):
        ix=select[torch.randint(len(select),(192,))]
        loss=nn.functional.smooth_l1_loss(net(x[ix]),y[ix],beta=.25)
        opt.zero_grad();loss.backward();opt.step()
        if i%50==49:
            with torch.no_grad():
                v=nn.functional.smooth_l1_loss(net(x[val]),y[val],beta=.25).item()
                if v<best:
                    best=v
                    for j,layer in enumerate([net[0],net[2],net[4]]):
                        a[f'feedback_w{j}']=layer.weight.detach().numpy().copy()
                        a[f'feedback_b{j}']=layer.bias.detach().numpy().copy()
    f=x[val].numpy()
    for j in range(3):
        f=f@a[f'feedback_w{j}'].T+a[f'feedback_b{j}']
        if j<2:f=np.tanh(f)
    baseline=np.array(raw)[val].reshape(-1,2,2)
    residual=f.reshape(-1,2,2)*.01
    # Choose interpolation strength only on held-back training parents.
    grid=np.arange(0.,1.01,.1)
    strength=grid[np.argmin([np.mean(np.linalg.norm(baseline+s*residual,axis=-1),axis=0) for s in grid],axis=0)]
    a['feedback_gain']=np.repeat(strength,2)
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/'model.npz';np.savez_compressed(path,**a)
    (args.out/'config.json').write_text(json.dumps(dict(sha256=sha256(path.read_bytes()).hexdigest()))+'\n')
    print('val error mm, before and after',np.median(1000*np.linalg.norm(baseline,axis=-1),axis=0),
          np.median(1000*np.linalg.norm(baseline+residual*strength[None,:,None],axis=-1),axis=0),'gain',strength)
if __name__=='__main__':main()
