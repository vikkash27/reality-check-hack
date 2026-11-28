"""NumPy inference for a newly fitted standalone six-view feedback action head."""
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .data import CONTEXTS,context,features


def image(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded,validate=True))) as im:
        # Match the cached original loader's 640x360 -> 192x108 -> 40x24 path.
        im=im.convert("RGB").resize((192,108),Image.Resampling.BILINEAR)
        return np.asarray(im.resize((40,24),Image.Resampling.BILINEAR))


class FeedbackPolicy:
    def __init__(self,root):
        root=Path(root)
        self.config=json.loads((root/"config.json").read_text())
        with np.load(root/"action_model.npz",allow_pickle=False) as z:self.w=dict(z)
        self.episode=None
        self.context=None
        self.stage="start"

    def predict(self,x):
        for k in ("one","two"):
            x=np.maximum(x@self.w[k+"_w"].T+self.w[k+"_b"],0)
        logits=(x@self.w["out_w"].T+self.w["out_b"]).reshape(-1,6,7)
        return np.concatenate((np.tanh(logits[:,:,:6])*.05,
            1/(1+np.exp(-np.clip(logits[:,:,6:],-30,30)))),axis=2)

    def act(self,obs):
        if obs["episode_id"]!=self.episode:
            self.episode=obs["episode_id"]
            self.cache={}
            self.expected=0
            self.command=np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])
            self.context=context(obs["instruction"])
            self.goal=[image(obs["goal"][v]) for v in ("wrist","left","right")]
            self.stage="learned_feedback" if self.context in self.config["trained_contexts"] else "untrained_context"
        step=obs["step"]
        if step in self.cache:return self.cache[step]
        if step!=self.expected:self.stage="step_mismatch"
        if self.stage=="learned_feedback":
            current=[image(obs["images"][v]) for v in ("wrist","left","right")]
            state=[*obs["proprio"]["joint_pos"],obs["proprio"]["gripper"]]
            x=features(np.asarray([[*current,*self.goal]]),[state],[step],[CONTEXTS.index(self.context)])
            result=self.predict(x)[0,:4]
            result[:,:6]=np.clip(result[:,:6],-.018,.018)
            limits=np.array([2*np.pi,2*np.pi,np.deg2rad(160),2*np.pi,2*np.pi,2*np.pi])
            for row in result:
                following=np.clip(self.command+row[:6],-limits,limits)
                row[:6]=following-self.command
                self.command=following
        else:result=np.tile([0,0,0,0,0,0,1.],(4,1))
        packet=dict(type="action_chunk",actions=[dict(type="joint_delta",values=r[:6].tolist(),gripper=float(r[6])) for r in result])
        self.expected=step+4
        self.cache[step]=packet
        return packet

    def diagnostics(self):
        return dict(stage=self.stage,reason=None if self.stage=="learned_feedback" else self.stage,job=self.context)
