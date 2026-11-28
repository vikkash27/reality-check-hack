import argparse
from collections import Counter
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from actor import poly,state_features,token,wrist_basis


def fit(args):
    torch.manual_seed(1580);torch.set_num_threads(3);rng=np.random.default_rng(1580)
    a=dict(np.load(args.root/'vision.npz'))
    scenes=np.load(args.root/'scene_check.npz')
    maps=[]
    for j in range(2):
        x=np.stack([wrist_basis(u[0,j]) for u in scenes['x']])
        y=scenes['y'][:,j]
        w=np.ones((len(x),1))
        for k in range(8):
            coef=np.linalg.lstsq(x*w,y*w,rcond=1e-7)[0]
            w=np.minimum(1,.004/np.maximum(1e-6,np.linalg.norm(x@coef-y,axis=1)))[:,None]
        maps.append(coef)
    a['wrist_map']=np.array(maps)
    groups={};rows=[];names=set()
    for p in sorted((args.root/'train').glob('*.npz')):
        with np.load(p) as d:
            # Use completed transitions and successful endings as imitation supervision.
            # The last unfinished segment of an unsuccessful episode has no verified endpoint.
            tags=list(d['tag']); labels=[tags[0],*tags[:-1]]
            xy=np.r_[d['source_xyz'][:2],d['seat_xy']];text=token(str(d['instruction']))
            ticks=d['tick'];command=d['command'];state=d['state'];action=d['action']
            for mode, inds in groupby(range(len(labels)),lambda i:labels[i]):
                ids=list(inds); j=ids[-1]
                if j+1>=len(labels) and not bool(d['success']):
                    continue
                if len(ids)<2:continue
                end=min(len(action),int(ticks[j]+6))
                q_end=command[j]+action[ticks[j]:end,:6].sum(axis=0)
                target=np.r_[q_end,np.median(action[ticks[ids[0]]:end,6])]
                groups.setdefault(mode,[]).append((xy,target))
                names.add(mode)
                for i in ids:
                    prev='__start__' if i==0 else labels[i-1]
                    age=0 if i==0 else 6*next((k for k in range(1,i+1) if labels[i-k]!=prev),i+1)-6
                    rows.append((mode,prev,age,ticks[i],state[i],command[i],xy,text))
    names=sorted(names)+['__start__'];n=len(names);weights=[]
    for mode in names[:-1]:
        xs,ys=zip(*groups[mode]);x=np.array([poly(z) for z in xs]);y=np.array(ys)
        w=np.ones((len(x),1));prior=rng.normal(0,.001,(x.shape[1],7))
        for k in range(4):
            # Ridge update from a random initial linear layer, with robust fit to each output branch.
            reg=np.eye(x.shape[1])*.003;reg[0,0]=.000001
            beta=np.linalg.solve(x.T@(w*x)+reg,x.T@(w*y)+reg@prior)
            w=np.minimum(1,.05/np.maximum(.001,np.linalg.norm((x@beta-y)[:,:5],axis=1)))[:,None]
        weights.append(beta)
    weights.append(np.zeros_like(weights[0]));a['joint']=np.array(weights)
    xx=[];yy=[];sw=[]
    usable=[r for r in rows if r[1] in names]
    for mode,prev,age,t,state,command,xy,text in usable:
        ik=names.index(prev);label=names.index(mode)
        for j in range(2):
            v=xy+(rng.normal(0,.003,4) if j else 0)
            heads=poly(v)@a['joint']
            xx.append(state_features(heads,ik,age,t,state,command,heads[ik],text));yy.append(label)
            sw.append(3. if ik!=label else 1.)
    x=torch.from_numpy(np.array(xx,dtype='float32'));y=torch.tensor(yy); wt=torch.tensor(sw)
    net=nn.Sequential(nn.Linear(x.shape[1],96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,n))
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    for i in range(2200):
        ids=torch.randint(len(x),(384,))
        loss=(nn.functional.cross_entropy(net(x[ids]),y[ids],reduction='none')*wt[ids]).mean()
        opt.zero_grad();loss.backward();opt.step()
    for i,m in enumerate((net[0],net[2],net[4])):
        a[f'transw{i}']=m.weight.detach().numpy();a[f'transb{i}']=m.bias.detach().numpy()
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/'model.npz';np.savez_compressed(path,**a)
    (args.out/'config.json').write_text(json.dumps(dict(sha256=sha256(path.read_bytes()).hexdigest()))+'\n')
    (args.out/'fit.json').write_text(json.dumps(dict(episodes=len(list((args.root/'train').glob('*.npz'))),names=names,
                  rows=len(usable),seed=1580,segments={k:len(v) for k,v in groups.items()}),indent=2))
    print(names,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    fit(p.parse_args())
