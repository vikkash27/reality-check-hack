"""Refresh source and seat estimates from all six camera views at every decision."""
import numpy as np
from actor import LearnedActor, read_pixels, wrist_basis, poly, dense, state_features, token
from vision import patches,points
from features import features


class FeedbackActor(LearnedActor):
    def act(self,obs):
        key=(obs['episode_id'],obs['step'])
        if self.last==key:
            return self.packet
        uv=points(patches(read_pixels(obs)),self.a)
        if self.episode!=key[0] or key[1]==0:
            self.reset_uv=uv
            self.prior=np.array([wrist_basis(uv[0,j])@self.a['wrist_map'][j] for j in range(2)]).ravel()
        state=np.r_[obs['proprio']['joint_pos'],obs['proprio']['gripper'],obs['proprio']['ee_pos']]
        f=features(uv,self.reset_uv,self.prior,state,key[1])
        for j in range(3):
            f=f@self.a[f'feedback_w{j}'].T+self.a[f'feedback_b{j}']
            if j<2:f=np.tanh(f)
        self.xy=self.prior+f*.01*self.a['feedback_gain']
        # Initialize recurrent motor state here so the parent uses the refreshed estimate on every call.
        if self.episode!=key[0] or key[1]==0:
            self.episode=key[0];self.mode=len(self.a['joint'])-1;self.age=0;self.command=state[:6].copy()
        heads=poly(self.xy)@self.a['joint']
        inp=state_features(heads,self.mode,self.age,key[1],state,self.command,heads[self.mode],token(obs['instruction']))
        mode=int(np.argmax(dense(self.a,inp,'trans')))
        self.age=self.age+6 if mode==self.mode else 6
        self.mode=mode
        target=heads[mode]
        diff=target[:6]-self.command
        delta=diff/max(6.,np.max(np.abs(diff))/.028)
        self.command+=6*delta
        self.packet=dict(type="action_chunk",actions=[dict(type="joint_delta",values=delta.tolist(),
                         gripper=float(np.clip(target[6],0,1))) for _ in range(6)])
        self.last=key
        return self.packet
