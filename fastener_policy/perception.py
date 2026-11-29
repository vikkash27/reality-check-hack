"""Estimate the fixture and printed parts from RGB and the calibrated wrist bracket."""
import base64
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .geometry import Camera, tripod


def decode(value):
    return cv2.imdecode(np.frombuffer(base64.b64decode(value), np.uint8), cv2.IMREAD_COLOR)


def rotate_xy(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(xy) @ np.array([[c, s], [-s, c]])


def fixture_mask(im):
    b, g, r = cv2.split(im.astype(np.int16))
    return ((b-r > 30) & (g-r > 22) & (b > .83*g)).astype('uint8')


def gray_parts(im):
    # The table is textured. The printed parts have neutral, generally brighter faces.
    lo, hi = im.min(2), im.max(2)
    return ((lo > 102) & ((hi-lo) < 36)).astype('uint8')


def hull(im):
    contours, _ = cv2.findContours(fixture_mask(im), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in contours if cv2.contourArea(c) > 400]
    if not cs:
        return None
    biggest = max(cs, key=cv2.contourArea)
    return cv2.convexHull(biggest).reshape(-1, 2).astype(float)


ANGLES = np.arange(64) * (2*np.pi/64)
DIRECTIONS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])
CORNERS = np.array([(x, y, z) for lo, hi, h in [(-.125,.125,.022),(-.026,.125,.115)]
                    for x in [lo, hi] for y in [-.115,.115] for z in [0., h]])
TOP = np.array([[x,y] for x in [-.026,.125] for y in [-.115,.115]])


def contour_support(points):
    return (points @ DIRECTIONS).max(axis=0)


class Fixture:
    def __init__(self, cell, spec):
        self.z = cell['table_z_in_base']
        nom = cell['fixture']['nominal']
        self.pose = np.r_[nom['xy'], np.deg2rad(nom['yaw_deg'])]
        self.seats = {'tray': np.array([-.0735, 0])}
        for seat in spec['bores'] + spec['hex_pockets']:
            self.seats[seat['id']] = np.array(seat['xy'])*.001
        self.spec = spec
        self.sides = {k:tripod(cell['cameras'][k]) for k in ('left','right')}

    def world(self, local):
        return np.column_stack([rotate_xy(local[:,:2], self.pose[2])+self.pose[:2], local[:,2]+self.z])

    def seat(self, name):
        return rotate_xy(self.seats[name], self.pose[2])+self.pose[:2]

    def fit(self, views):
        pairs = [(c, contour_support(h)) for c, im in views if (h:=hull(im)) is not None
                 and (h.min(0)>1).all() and (h.max(0)<[638,358]).all()]
        if not pairs:
            return
        def residual(p):
            xyz = np.column_stack([rotate_xy(CORNERS[:,:2], p[2])+p[:2], CORNERS[:,2]+self.z])
            return np.concatenate([contour_support(c.pixels(xyz))-s for c,s in pairs])
        self.pose = least_squares(residual, self.pose, loss='soft_l1', f_scale=1.4,
                                  max_nfev=45).x

    def calibrate(self, goals):
        xyz = self.world(CORNERS)
        for role, nominal in self.sides.copy().items():
            h = hull(goals[role])
            if h is None:
                continue
            support = contour_support(h)
            def adjusted(delta):
                return Camera(nominal.pos+delta[:3], Rotation.from_rotvec(delta[3:]).as_matrix() @ nominal.axes, 54.9)
            def residual(delta):
                return np.r_[contour_support(adjusted(delta).pixels(xyz))-support, delta[:3]/.010, delta[3:]/.025]
            delta = least_squares(residual, np.zeros(6), bounds=(-.10,.10), loss='soft_l1', f_scale=1.4).x
            self.sides[role] = adjusted(delta)

    def goal_seat(self, part, initial, goals):
        names = ['tray'] + [s for s in self.seats if s.startswith('bore' if part=='bolt' else 'hex')]
        scores = {}
        for name in names:
            is_tray = name == 'tray'
            centre = [*self.seat(name), self.z+(.027 if is_tray else .119)]
            scores[name] = 0
            for role,camera in self.sides.items():
                u,v = np.round(camera.pixels(centre)).astype(int)
                if not (0<=u<640 and 0<=v<360):
                    continue
                radius = 14 if is_tray else 8
                roi = np.s_[max(0,v-radius):v+radius+1,max(0,u-radius):u+radius+1]
                diff = cv2.absdiff(goals[role][roi], initial[role][roi]).max(2)
                scores[name] += np.mean((diff>24) & (gray_parts(goals[role][roi])!=0))
        return max(scores,key=scores.get), scores


@dataclass
class View:
    camera: Camera
    mask: np.ndarray


@dataclass
class Part:
    kind: str
    size: str
    centre: np.ndarray  # bolt midpoint between its end faces
    axis: np.ndarray    # toward the bolt head, or normal to the ring
    yaw: float          # flat normal of a nut
    dims: dict
    error: float
    change: float = 0.


def samples(d, yaw, pitch):
    """Points on the kit outline. The local origin is the midpoint between end faces."""
    c,s = np.cos(yaw),np.sin(yaw)
    cp,sp = np.cos(pitch),np.sin(pitch)
    axis = np.array([c*cp,s*cp,sp])
    across = np.array([-s,c,0.])
    up = np.cross(axis, across)
    def ring(along, radius, angles):
        return along*axis + radius*(np.cos(angles)[:,None]*across + np.sin(angles)[:,None]*up)
    if d['kind']=='bolt':
        total = d['length']+d['head_height']
        split = total/2-d['head_height']
        head_angles = np.arange(6)*np.pi/3
        rings = [ring(x,d['across_flats']/np.sqrt(3),head_angles) for x in (split,total/2)]
        rings.extend(ring(x,d['diameter']/2,ANGLES[::4]) for x in (-total/2,split))
    else:
        if d['kind']=='nut':
            # At pitch=pi/2 the hex normals are yaw + k*pi/3.
            radius = d['across_flats']/np.sqrt(3)
            angles = np.arange(6)*np.pi/3
        else:
            radius = d['outer_diameter']/2
            angles = ANGLES[::2]
        rings = [ring(x,radius,angles) for x in [-d['thickness']/2,d['thickness']/2]]
    return np.concatenate(rings), axis


def contours(view):
    cs,_ = cv2.findContours(view.mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    return [c[:,0,:].astype(float) for c in cs if 10<cv2.contourArea(c)<9500
            and not (c[:,0,:].min(0)<2).any() and not (c[:,0,:].max(0)>[637,357]).any()]


def find_parts(views, catalog, kinds, fixture, before, goals):
    # Carve a coarse table volume. A second wrist pose resolves the depth of a standing bolt.
    z0 = fixture.z
    resolution = .005
    xs = np.arange(.30, 1.04, resolution)
    ys = np.arange(-.62, .42, resolution)
    zs = z0+np.arange(.003,.153,resolution)
    xx,yy,zz = np.meshgrid(xs,ys,zs,indexing='ij')
    xyz = np.stack([xx,yy,zz],axis=-1)
    votes = np.zeros(xx.shape, np.int8)
    visible = np.zeros_like(votes)
    records = []
    for view in views:
        uv = view.camera.pixels(xyz)
        u,v = np.rint(uv).astype(int).transpose(3,0,1,2)
        valid = (u>2)&(u<637)&(v>2)&(v<352)
        # Fingers and palm occupy the bottom centre of the wrist frame.
        valid &= ~((v>211)&(u>165)&(u<510))
        visible += valid
        votes += valid & (view.mask[v.clip(0,359),u.clip(0,639)]>0)
        records.append(contours(view))
    keep = (votes>=2) & (votes==visible)
    local = rotate_xy(xyz[:,:,:1,:2]-fixture.pose[:2],-fixture.pose[2])
    keep &= ~((np.abs(local[...,0])<.125)&(np.abs(local[...,1])<.115))
    xy_mask = (keep.sum(2)>=1).astype('uint8')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(xy_mask,8)
    parts = []
    for i in range(1,count):
        if not 5<=stats[i,cv2.CC_STAT_AREA]<=510:
            continue
        pts = xyz[keep & (labels[:,:,None]==i)]
        mid = (pts.max(0)+pts.min(0))/2
        targets = []
        for view, cs in zip(views,records):
            uv = view.camera.pixels(mid)
            choices = [c for c in cs if cv2.pointPolygonTest(c.astype('float32'),tuple(uv),True)>-5]
            if choices and not (uv[1]>212 and 165<uv[0]<510):
                targets.append((view.camera, contour_support(min(choices,key=lambda c: np.linalg.norm(c.mean(0)-uv)))))
        if len(targets)<2:
            continue
        changed = 0.
        for role,cam in fixture.sides.items():
            u,v = np.rint(cam.pixels(mid)).astype(int)
            if 5<u<635 and 5<v<355:
                box=np.s_[v-5:v+6,u-5:u+6]
                diff=cv2.absdiff(before[role][box],goals[role][box]).max(2)
                changed=max(changed,np.mean((diff>20)&(gray_parts(before[role][box])>0)))
        _,vec = np.linalg.eigh(np.cov(pts.T))
        axis=vec[:,-1]
        angle=np.arctan2(axis[1],axis[0])
        tilt=np.arcsin(np.clip(axis[2],-1,1))
        best = {}
        for d in catalog:
            kind=d['kind']
            if kind not in kinds:
                continue
            if kind=='bolt':
                seeds=[(angle,tilt),(angle+np.pi,-tilt)]
            else:
                seeds=[(0.,np.pi/2)]
                if kind=='nut' and np.ptp(pts[:,2])>.027:
                    seeds.append((angle+np.pi/2,0.))
            for a,t in seeds:
                def shape(p):
                    body,axis=samples(d,p[2],p[3])
                    centre=np.r_[p[:2],z0-body[:,2].min()]
                    return body+centre,centre,axis
                def residual(p):
                    obj,_,_=shape(p)
                    return np.concatenate([contour_support(cam.pixels(obj))-s for cam,s in targets])
                fit = least_squares(residual,[*mid[:2],a,t],loss='soft_l1',f_scale=2.,max_nfev=24)
                err=np.mean(np.minimum(abs(fit.fun),12.))
                if kind not in best or err<best[kind].error:
                    _,center,direction=shape(fit.x)
                    best[kind]=Part(kind,d['size'],center,direction,fit.x[2],d,err,changed)
        if best:
            parts.extend(best.values())
    return parts
