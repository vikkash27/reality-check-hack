"""Phase-aware standalone action inference with a transition graph learned from training."""
import json
from pathlib import Path
import numpy as np
from ..v2.model import FeedbackPolicy


class PhasePolicy(FeedbackPolicy):
    def __init__(self,root):
        root=Path(root)
        self.config=json.loads((root/'config.json').read_text())
        with np.load(root/'phase_action_model.npz',allow_pickle=False) as z:self.w=dict(z)
        self.episode=None
        self.context=None
        self.stage='start'
        self.phase=None

    def logits(self,x):
        return np.maximum(x@self.w['phase_one_w'].T+self.w['phase_one_b'],0)@self.w['phase_out_w'].T+self.w['phase_out_b']

    def actions(self,x,p):
        x=np.concatenate((x,p),axis=1)
        for key in ('action_one','action_two'):
            x=np.maximum(x@self.w[key+'_w'].T+self.w[key+'_b'],0)
        out=(x@self.w['action_out_w'].T+self.w['action_out_b']).reshape(-1,6,7)
        return np.concatenate((np.tanh(out[:,:,:6])*.05,1/(1+np.exp(-np.clip(out[:,:,6:],-30,30)))),axis=2)

    def predict(self,x):
        labels=self.config['phases']
        logits=self.logits(x)[0]
        probability=np.exp(logits-logits.max());probability/=probability.sum()
        if self.phase is None:
            available=self.config['starts'][self.context]
            self.phase=max(available,key=lambda p:probability[labels.index(p)])
        else:
            successors=self.config['edges'][self.context].get(self.phase,[])
            allowed=set(successors)|{self.phase}
            proposal=max(allowed,key=lambda p:probability[labels.index(p)])
            if probability[labels.index(proposal)]>=self.config['phase_transition_minimum'] and probability[labels.index(proposal)]>=self.config['phase_transition_probability_ratio']*probability[labels.index(self.phase)]:
                self.phase=proposal
        phase=np.eye(len(labels),dtype=np.float32)[[labels.index(self.phase)]]
        out=self.actions(x,phase)
        out[:,:,:6]=np.clip(out[:,:,:6],-self.config['joint_cap_rad'],self.config['joint_cap_rad'])
        return out

    def act(self,obs):
        if obs['episode_id']!=self.episode:self.phase=None
        return super().act(obs)

    def diagnostics(self):
        return dict(super().diagnostics(),learned_phase=self.phase,joint_cap_rad=self.config['joint_cap_rad'])
