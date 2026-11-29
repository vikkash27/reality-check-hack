"""Register the M30 fastener silhouette in RGB against its published head and shank geometry."""
from functools import lru_cache
import math

import cv2
import numpy as np

from kinematics import TABLE_Z, on_plane, rz
from vision import decode
from fixture.perception import _components, _fixture, _project, _side_camera

DIRECTIONS = np.column_stack([np.cos(np.arange(16)*np.pi/16), np.sin(np.arange(16)*np.pi/16)])


@lru_cache(maxsize=1)
def rings():
    points=[]
    for x, radius, n in ((-.05935,.0145,12),(.04065,.015,12),(.04065,.046/np.sqrt(3),6),
                         (.0560,.046/np.sqrt(3),6),(.05935,.022,6)):
        a=np.arange(n)*2*np.pi/n
        points.extend(np.column_stack([np.full(n,x),radius*np.cos(a),radius*np.sin(a)]))
    return np.array(points)


def candidates(fixture_yaw):
    poses=[]
    for label,angle,headings,z in (
        ("lying",.080,np.arange(-np.pi,np.pi,np.radians(6)),.0196),
        ("standing",-np.pi/2,[0.],.05935),
        ("leaning",-1.03,[fixture_yaw],.0625),
    ):
        pitch=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        for heading in headings:
            poses.append((label,float(heading),z,rings() @ pitch @ rz(heading).T))
    return poses


def estimate(obs):
    registration=_fixture(obs["goal"]["wrist"])
    if registration is None:return None
    origin,yaw=registration
    cam=_side_camera(obs["goal"]["right"],obs["goal"]["wrist"])
    image=decode(obs["images"]["right"]).astype(np.int16)
    goal=decode(obs["goal"]["right"]).astype(np.int16)
    mask=((image-goal).mean(2)>18)&(np.ptp(image,axis=2)<55)&(image.mean(2)>102)
    models=candidates(yaw)
    verts=np.stack([row[3] for row in models])
    heights=TABLE_Z+np.array([row[2] for row in models])
    best=None
    for pixels in _components(mask,85):
        hull=cv2.convexHull(pixels.astype("f")).reshape(-1,2)
        uv=(hull.max(0)+hull.min(0))*.5
        xyz=on_plane(uv,cam,heights)
        for _ in range(2):
            projected=_project(verts+xyz[:,None,:],cam)
            shift=uv-(projected.max(1)+projected.min(1))*.5
            xyz=on_plane(_project(xyz,cam)+shift,cam,heights)
        loc=(xyz[:,:2]-origin) @ rz(yaw)[:2,:2]
        valid=(xyz[:,0]>.37)&(xyz[:,0]<.90)&(xyz[:,1]>-.61)&(xyz[:,1]<-.08)
        projected=_project(verts+xyz[:,None,:],cam)@DIRECTIONS.T
        boundary=hull@DIRECTIONS.T
        err=(np.abs(projected.max(1)-boundary.max(0))+np.abs(projected.min(1)-boundary.min(0))).mean(1)
        # A leaning shank touches the tall face. Its midpoint is half a
        # shank plus the projected radius outside the face.
        lean_dist=np.linalg.norm([loc[-1,0]-(.125+.05935*math.cos(1.03)+.015*math.sin(1.03)),
                                  max(0., abs(loc[-1,1])-.115)])
        err[-1] += 220*lean_dist
        if lean_dist<.018:
            err[-1] -= 3
        err[~valid]=np.inf
        j=int(np.argmin(err))
        if err[j]<5.5 and (best is None or err[j]<best[0]):
            label,heading,z,_=models[j]
            best=(err[j],dict(pose=label,body_xy=xyz[j,:2],heading=heading,body_height=z,
                              residual_px=float(err[j]),source="right"))
    return None if best is None else best[1]
