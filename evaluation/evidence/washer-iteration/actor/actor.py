"""Scratch-trained observation encoder, recurrent latent classifier and joint-action head."""
import base64
from hashlib import blake2s,sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import numpy as np
from PIL import Image
from rc_sdk.policy import Policy
from vision import patches,points


def token(text):
    result=np.zeros(20)
    for word in re.findall(r'[a-z0-9]+',text.lower()):
        idx=int.from_bytes(blake2s(word.encode(),digest_size=2).digest(),'little')%len(result)
        result[idx]=1
    return result


def read_pixels(obs):
    return np.stack([np.asarray(Image.open(BytesIO(base64.b64decode(obs[k][v]))).convert('RGB')
                    .resize((96,54),Image.Resampling.BILINEAR))
                    for k in ('images','goal') for v in ('wrist','left','right')])


def poly(p):
    x,y,u,v=(p-np.array([.61,-.38,.61,.09]))*7
    return np.array([1,x,y,u,v,x*x,y*y,u*u,v*v,x*y,u*v,x*u,y*v,x*v,y*u])


def wrist_basis(uv):
    u,v=(uv-np.array([48.,27.]))/35.
    return np.array([1.,u,v,u*u,u*v,v*v,u**3,u*u*v,u*v*v,v**3])


def state_features(code, previous, age, t, state, command, endpoint, text):
    return np.r_[np.eye(len(code))[previous],np.clip(age/50,0,5), np.clip(t/300,0,4),
                 (state[:6]-command)*10, state[6],state[7:]*3,command*.5,
                 np.clip((command-endpoint[:6])*10,-3,3),
                 np.max(np.abs(command-endpoint[:6]))*4,(endpoint[6]-state[6]),text]


def dense(a,x,name):
    for i in range(2):
        x=np.maximum(0,x@a[f'{name}w{i}'].T+a[f'{name}b{i}'])
    return x@a[f'{name}w2'].T+a[f'{name}b2']


class LearnedActor(Policy):
    def load(self):
        root=Path(os.environ.get('RC_WEIGHTS_DIR','/weights'))
        path=root/'model.npz'
        if sha256(path.read_bytes()).hexdigest()!=json.loads((root/'config.json').read_text())['sha256']:
            raise ValueError('Learned actor checksum mismatch')
        self.a=dict(np.load(path,allow_pickle=False))
        self.episode=None
        self.last=None

    def act(self,obs):
        step=obs['step'];a=self.a
        key=(obs['episode_id'],step)
        if self.last==key:
            return self.packet
        state=np.r_[obs['proprio']['joint_pos'],obs['proprio']['gripper'],obs['proprio']['ee_pos']]
        text=token(obs['instruction'])
        if self.episode!=key[0] or step==0:
            self.episode=key[0]; self.mode=len(a['joint'])-1; self.age=0
            self.command=state[:6].copy()
            uv=points(patches(read_pixels(obs)),a)
            self.xy=np.stack([wrist_basis(uv[0,j])@a['wrist_map'][j] for j in range(2)]).ravel()
        feat=poly(self.xy)
        heads=feat@a['joint']
        ctx=state_features(heads,self.mode,self.age,step,state,self.command,heads[self.mode],text)
        mode=int(np.argmax(dense(a,ctx,'trans')))
        self.age=self.age+6 if mode==self.mode else 6
        self.mode=mode
        desired=heads[mode]
        diff=desired[:6]-self.command
        delta=diff/max(6.,np.max(np.abs(diff))/.028)
        grip=float(np.clip(desired[6],0,1))
        self.command+=6*delta
        self.packet={'type':'action_chunk','actions':[dict(type='joint_delta',values=delta.tolist(),gripper=grip) for _ in range(6)]}
        self.last=key
        return self.packet

    def diagnostics(self):
        return dict(stage='learned',latent=int(self.mode),xy=self.xy.tolist())
