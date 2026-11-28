"""Train-only measured future-state supervision. Nothing here is used by the participant."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..fit import Data
from ..model import SpatialPolicy


def future_observations(frame, state):
    frame=np.asarray(frame)
    state=np.asarray(state)
    if state.shape!=(len(frame),7) or len(frame)==0 or np.any(np.diff(frame)<=0) or not np.isfinite(state).all():
        raise ValueError("Frames and measured states must be ordered within one trajectory")
    future=np.searchsorted(frame,frame+24)
    source=np.flatnonzero(future<len(frame))
    destination=future[source]
    elapsed=frame[destination]-frame[source]
    eligible=elapsed<=40
    source,destination=source[eligible],destination[eligible]
    # Invalid rows have no label. Their NaNs never enter the auxiliary loss.
    target=np.full((len(frame),7),np.nan,dtype=np.float32)
    target[source,:6]=state[destination,:6]-state[source,:6]
    target[source,6]=state[destination,6]
    return target,np.isfinite(target).all(1),frame[destination]-frame[source]


class FutureData(Data):
    def __init__(self, rows):
        super().__init__(Path("/"),rows)
        labels,masks,gaps=[],[],[]
        for r in rows:
            with np.load(r["file"],allow_pickle=False) as z:
                label,valid,gap=future_observations(z["frame"],z["state"])
            labels.append(label)
            masks.append(valid)
            gaps.extend(gap.tolist())
        self.future=torch.from_numpy(np.concatenate(labels)).cuda()
        self.future_valid=torch.from_numpy(np.concatenate(masks)).cuda()
        self.future_gaps=np.array(gaps,dtype=int)

    def summary(self):
        report=super().summary()
        return {**report,"parents":len(set(self.parents)),"trajectories":len(self.parents),
                "future_valid":len(self.future_gaps),"future_omitted":len(self.group)-len(self.future_gaps),
                "future_delta_ticks":[int(self.future_gaps.min()),int(np.median(self.future_gaps)),int(self.future_gaps.max())]}


@dataclass
class Scales:
    mean: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def fit(cls,data):
        true=data.future[data.future_valid,:6]
        return cls(true.mean(0),true.std(0).clamp_min(.04))


class TrainingModel(nn.Module):
    """Capture fused features for a training head, while preserving the exact old policy state keys."""
    def __init__(self):
        super().__init__()
        self.policy=SpatialPolicy()
        self.auxiliary=nn.Sequential(nn.Linear(256,96),nn.SiLU(),nn.Linear(96,7))
        self._captured=None
        self.policy.fuse.register_forward_hook(self._capture)

    def _capture(self,module,args,output):
        self._captured=output

    def forward(self,*inputs):
        action=self.policy(*inputs)
        prediction=self.auxiliary(self._captured).float()
        self._captured=None
        return action,prediction


def auxiliary_loss(prediction, truth, valid, scales):
    # Index first to keep missing terminal labels out of arithmetic entirely.
    prediction=prediction[valid]
    truth=truth[valid]
    if len(truth)==0:
        return prediction.sum()
    normal=(truth[:,:6]-scales.mean)/scales.scale
    q=F.smooth_l1_loss(prediction[:,:6],normal,beta=.4)
    grip=F.smooth_l1_loss(prediction[:,6].sigmoid(),truth[:,6],beta=.1)
    return q+grip
