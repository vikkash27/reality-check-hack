import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from vision import GRID, patches, points, coords_features

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    torch.manual_seed(415);torch.set_num_threads(3);rng=np.random.default_rng(415)
    xs=[];ys=[];kept=[]
    for path in sorted(args.root.glob('*.npz')):
        with np.load(path) as d:
            pix=d['image']; uv=d['uv'].astype('float32');xy=d['xy']
        kept.append((pix,uv,xy))
        if len(kept)%8==0:
            continue
        feat=patches(pix)
        ds=((GRID[None,:,:,None,:]-uv[:,None,None,:,:])**2).sum(-1)
        mask=(rng.random(ds.shape[:3])<.023)|(ds.min(-1)<42)
        xs.append(feat[mask]);ys.append(np.exp(-ds[mask]/4.))
    x=torch.from_numpy(np.concatenate(xs));y=torch.from_numpy(np.concatenate(ys))
    net=nn.Sequential(nn.Linear(x.shape[1],40),nn.ReLU(),nn.Linear(40,28),nn.ReLU(),nn.Linear(28,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for t in range(1800):
        ids=torch.randint(len(x),(896,))
        loss=nn.functional.binary_cross_entropy_with_logits(net(x[ids]),y[ids],pos_weight=torch.tensor([10.,10.]))
        opt.zero_grad();loss.backward();opt.step()
    arrays={}
    for i,layer in enumerate([net[0],net[2],net[4]]):
        arrays[f'vision_w{i}']=layer.weight.detach().numpy();arrays[f'vision_b{i}']=layer.bias.detach().numpy()
    uv_pred=np.array([points(patches(k[0]),arrays) for k in kept])
    feats=np.array([coords_features(u) for u in uv_pred])
    targets=np.array([k[2] for k in kept])
    train=np.arange(len(kept))%8!=7
    maps=[]
    for j in range(2):
        a=feats[train,j]; b=targets[train,j]
        coef=np.linalg.lstsq(a,b,rcond=1e-6)[0]
        for _ in range(4):
            err=np.linalg.norm(a@coef-b,axis=-1)
            w=np.minimum(1,.008/np.maximum(1e-6,err))[:,None]
            coef=np.linalg.lstsq(w*a,w*b,rcond=1e-6)[0]
        maps.append(coef)
    arrays['to_world']=np.array(maps)
    pred=np.einsum('njf,jfk->njk',feats,arrays['to_world'])
    print('scene count',len(kept),'world error on withheld train scenes median / p90 mm',np.percentile(1000*np.linalg.norm((pred-targets)[~train],axis=-1),[50,90],axis=0), flush=True)
    np.savez_compressed(args.output,**arrays)
if __name__=='__main__':main()
