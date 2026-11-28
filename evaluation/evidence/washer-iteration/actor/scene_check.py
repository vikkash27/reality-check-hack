from pathlib import Path
import sys
import numpy as np
from vision import points,patches
root=Path(sys.argv[1]); m=dict(np.load(root/'vision.npz'))
xx=[]; yy=[]; uv0=[];kind=[]
for p in sorted((root/'scenes').glob('*.npz')):
    d=np.load(p);xx.append(points(patches(d['image']),m));yy.append(d['xy']);uv0.append(d['uv']);kind.append(str(d['instruction']))
x=np.array(xx);y=np.array(yy); uv=np.array(uv0)
np.savez(root/'scene_check.npz',x=x,y=y,uv=uv,kind=kind)
for v in [0,1,2]:
    print('uv err',v,np.percentile(np.linalg.norm(x[:,v]-uv[:,v],axis=-1),[50,90],axis=0))
    a=np.c_[np.ones(len(x)),x[:,v,0],x[:,v,0]**2,x[:,v,0,0]*x[:,v,0,1]]; b=y[:,0]
    train=np.arange(len(a))%8!=7;coef=np.linalg.lstsq(a[train],b[train],rcond=1e-6)[0]
    print('xy error mm',v,np.percentile(1000*np.linalg.norm(a[~train]@coef-b[~train],axis=-1),[50,90]))
