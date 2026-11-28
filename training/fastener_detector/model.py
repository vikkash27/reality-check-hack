"""Small multi-view-conditioned segmenter and metric prediction heads."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .panel import CAMERAS, FAMILIES

INPUT_SIZE = (320, 192)
MASK_THRESHOLD = .55
MIN_PATCH = 5
SIZE_SCALE_MM = 70.
HEIGHT_SCALE_M = .14
ARCH = "segment-320x192-v1"


class Block(nn.Sequential):
    def __init__(self, n_in, n_out, stride=1):
        super().__init__(
            nn.Conv2d(n_in,n_out,3,stride,padding=1,bias=False),
            nn.BatchNorm2d(n_out),
            nn.SiLU(),
            nn.Conv2d(n_out,n_out,3,padding=1,bias=False),
            nn.BatchNorm2d(n_out),
            nn.SiLU(),
        )


class FastenerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Block(4,12)
        self.d1 = Block(12,24,2)
        self.d2 = Block(24,40,2)
        self.d3 = Block(40,64,2)
        self.d4 = Block(64,96,2)
        self.u3 = Block(160,64)
        self.u2 = Block(104,40)
        self.u1 = Block(64,24)
        self.u0 = Block(36,16)
        self.out = nn.Conv2d(16,9,1)

    @staticmethod
    def merge(low, skip):
        return torch.cat((F.interpolate(low,size=skip.shape[-2:],mode="bilinear",align_corners=False),skip),1)

    def forward(self,x):
        s0 = self.stem(x)
        s1 = self.d1(s0)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        bottom = self.d4(s3)
        x = self.u3(self.merge(bottom,s3))
        x = self.u2(self.merge(x,s2))
        x = self.u1(self.merge(x,s1))
        x = self.u0(self.merge(x,s0))
        return self.out(x)


def frame(rgb, view):
    small = cv2.resize(rgb,INPUT_SIZE,interpolation=cv2.INTER_AREA).astype(np.float32)/255.
    camera = np.full((*small.shape[:2],1),CAMERAS.index(view)-1,dtype=np.float32)
    return np.concatenate((small,camera),axis=2).transpose(2,0,1)


@dataclass
class Detection:
    kind: str
    confidence: float
    pixels: np.ndarray
    size_mm: float
    elevation_deg: float
    height_m: float
    yaw_deg: float


def components(output, width=640, height=360):
    probabilities = output[:4].softmax(0).float().cpu().numpy()
    metrics = output[4:].float().cpu().numpy()
    winner = probabilities.argmax(0)
    detections = []
    for index, kind in enumerate(FAMILIES,1):
        accepted = (winner==index) & (probabilities[index] >= MASK_THRESHOLD)
        count, ids, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(accepted,dtype=np.uint8))
        for component in range(1,count):
            if stats[component,cv2.CC_STAT_AREA] < MIN_PATCH:
                continue
            region = ids == component
            scores = probabilities[index,region]
            values = np.average(metrics[:,region],axis=1,weights=scores)
            region_full = cv2.resize(region.astype(np.uint8),(width,height),interpolation=cv2.INTER_NEAREST)
            vy, vx = np.nonzero(region_full)
            size, elevation, z, co, si = values
            detections.append(Detection(kind,float(scores.mean()),np.column_stack((vx,vy)),
                float(np.clip(size,0.,1.3)*SIZE_SCALE_MM),float(np.clip(elevation,0.,1.)*90),
                float(np.clip(z,0.,1.1)*HEIGHT_SCALE_M),math.degrees(math.atan2(si,co))/2))
    return detections


class Detector:
    def __init__(self, weights, device="cuda"):
        from safetensors.torch import load_file

        self.device = device
        self.net = FastenerNet().to(device).eval()
        self.net.load_state_dict(load_file(weights,device=device),strict=True)

    @torch.inference_mode()
    def detect(self, images):
        names = list(images)
        if not names:
            return {}
        inputs = np.stack([frame(images[view],view) for view in names])
        pred = self.net(torch.from_numpy(inputs).to(self.device))
        return {view: components(result, images[view].shape[1], images[view].shape[0])
                for view,result in zip(names,pred)}
