"""Standalone conditional joint trajectory learned from admitted demonstrations."""
from pathlib import Path
import numpy as np

KNOTS=64
RIDGE=.8
LIMITS=np.array([2*np.pi,2*np.pi,np.deg2rad(160),2*np.pi,2*np.pi,2*np.pi])
HOME=np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])


class Primitive:
    def __init__(self,job,mean,scale,coefficients,bias,duration,count):
        self.job,self.mean,self.scale=job,mean,scale
        self.coefficients,self.bias=coefficients,bias
        self.duration=float(duration)
        self.count=int(count)
        n=len(mean)
        if scale.shape!=(n,) or coefficients.shape!=(n,KNOTS*7) or bias.shape!=(KNOTS*7,):
            raise ValueError("Invalid trajectory dimensions")
        if np.any(scale<=0) or not all(np.isfinite(x).all() for x in (mean,scale,coefficients,bias)):
            raise ValueError("Invalid fitted weights")

    @classmethod
    def fit(cls,job,features,traces):
        x=np.stack(features)
        mean=x.mean(0)
        scale=np.maximum(x.std(0),.001)
        scale[17:]=np.maximum(scale[17:],.02)*np.sqrt(x.shape[1]-17)*4
        x=(x-mean)/scale
        paths=[]
        duration=[]
        for command,action in traces:
            t=np.arange(len(command))/max(1,len(command)-1)
            grid=np.linspace(0,1,KNOTS)
            q=np.column_stack([np.interp(grid,t,command[:,j]) for j in range(6)])
            ids=np.minimum((grid*len(action)).astype(int),len(action)-1)
            paths.append(np.column_stack((q,action[ids,6])).ravel())
            duration.append(len(action))
        y=np.stack(paths)
        bias=y.mean(0)
        coefficients=x.T@np.linalg.solve(x@x.T+RIDGE*np.eye(len(x)),y-bias)
        return cls(job,mean,scale,coefficients,bias,np.median(duration),len(x))

    def reference(self,features,visual=True):
        x=(np.asarray(features)-self.mean)/self.scale
        if not visual: x[17:]=0
        path=(x@self.coefficients+self.bias).reshape(KNOTS,7)
        path[:,:6]=np.clip(path[:,:6],-LIMITS,LIMITS)
        path[0,:6]=HOME
        path[:,6]=np.clip(path[:,6],0,1)
        return path

    def save(self,path):
        with Path(path).open("xb") as f:
            np.savez_compressed(f,job=self.job,mean=self.mean,scale=self.scale,coefficients=self.coefficients,
                               bias=self.bias,duration=self.duration,count=self.count)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            return cls(str(z["job"]),z["mean"],z["scale"],z["coefficients"],z["bias"],z["duration"],z["count"])


class LearnedPolicy:
    """Own action generation from fitted references with generic joint tracking."""
    def __init__(self,root,visual=True):
        self.models={path.stem:Primitive.load(path) for path in Path(root).glob("*.npz")}
        self.visual=visual
        self.episode=None

    def act(self,obs):
        from .features import extract
        if obs["episode_id"]!=self.episode:
            self.episode=obs["episode_id"]
            self.history={}
            self.stage="start"
            self.command=HOME.copy()
            self.progress=0.
            self.reason=None
            self.job=None
            self.tail=0
            self.expected=0
            try:
                self.job,features,self.scene=extract(obs)
                model=self.models[self.job]
                self.path=model.reference(features,self.visual)
                self.duration=model.duration
                self.stage="learned_motion"
            except (ValueError,KeyError) as exc:
                self.reason=str(exc)
                self.stage="abstain"
        step=obs["step"]
        if step in self.history: return self.history[step]
        if step!=self.expected:
            self.reason="Unexpected step"
            self.stage="abstain"
        if self.stage in ("abstain","finished"):
            increments=np.zeros((4,6))
            grips=np.ones(4)
        else:
            following=min(1.,self.progress+4/self.duration)
            index=following*(KNOTS-1)
            first=int(np.floor(index))
            second=min(first+1,KNOTS-1)
            frac=index-first
            target=(1-frac)*self.path[first,:6]+frac*self.path[second,:6]
            delta=target-self.command
            delta/=max(1.,float(np.max(abs(delta)))/(.018*4))
            increments=np.repeat((delta/4)[None],4,axis=0)
            self.command+=delta
            measured=np.asarray(obs["proprio"]["joint_pos"])
            if np.max(abs(target-self.command))<.002 and np.max(abs(measured-self.command))<.18:
                self.progress=following
            grips=np.full(4,float(self.path[first,6]))
            if self.progress>=1.:
                self.tail+=4
                if self.tail>=32: self.stage="finished"
        packet=dict(type="action_chunk",actions=[dict(type="joint_delta",values=dq.tolist(),gripper=float(g))
                    for dq,g in zip(increments,grips)])
        self.expected=step+4
        self.history[step]=packet
        return packet

    def diagnostics(self):
        return dict(stage=self.stage,reason=self.reason,job=self.job,progress=self.progress,visual_enabled=self.visual)
