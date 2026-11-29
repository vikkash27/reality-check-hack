"""Recover a partially clipped public cyan fixture from its projected physical outline."""
import cv2
import numpy as np
from kinematics import HOME, TABLE_Z, on_plane
from vision import fixture

# Measured fixture envelope about the tray seat. Heights from table, in metres.
CORNERS = np.array([(width, depth, height) for width in (-.115, .115)
                    for depth, height in ((-.1985, .115), (-.0475, .115),
                                          (.0515, .022), (-.1985, 0.), (.0515, 0.))])


def _match(contour, shape, camera):
    # Score on a quarter-size image. Only unclipped physical corners can anchor a hypothesis.
    h,w = shape
    observed = np.zeros((h//4,w//4),np.uint8)
    cv2.drawContours(observed,[np.rint(contour/4).astype(np.int32)],-1,1,cv2.FILLED)
    poly = cv2.approxPolyDP(contour,2.5,True).reshape(-1,2)
    poly = np.array([(x,y) for x,y in poly if 3 < x < w-4 and 3 < y < h-4])
    if len(poly)<3: return None
    xyz_by_corner = np.array([on_plane(poly,camera,TABLE_Z+p[2])[:,:2] for p in CORNERS])
    eye, axes, focal = camera
    best = None
    def score(xy, heading):
        c,s=np.cos(heading),np.sin(heading)
        rot=np.array([[c,s],[-s,c]])
        corners=CORNERS.copy()
        corners[:,:2]=corners[:,:2]@rot+xy
        corners[:,2]+=TABLE_Z
        local=(corners-eye)@axes
        if np.min(local[:,2])<=0: return 0.
        uv=local[:,:2]/local[:,2:]*[focal,-focal]+[319.5,179.5]
        mask=np.zeros_like(observed)
        cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(uv/4).astype(np.int32)),1)
        return cv2.countNonZero(mask & observed)/max(1,cv2.countNonZero(mask | observed))
    for angle in np.deg2rad(np.arange(-21.,22.,3.)):
        c,s=np.cos(angle),np.sin(angle)
        offsets=CORNERS[:,:2] @ np.array([[c,s],[-s,c]])
        centers=(xyz_by_corner-offsets[:,None,:]).reshape(-1,2)
        for centre in centers:
            if not (.36<centre[0]<.87 and -.14<centre[1]<.3):continue
            quality=score(centre,angle)
            if best is None or quality>best[0]:
                best=(quality,centre,angle)
    if best is None:return None
    for delta in (.004,.002):
        _,centre,angle=best
        for dx in (-delta,0.,delta):
            for dy in (-delta,0.,delta):
                for dh in np.deg2rad([-1.,0.,1.]):
                    xy=centre+[dx,dy]
                    quality=score(xy,angle+dh)
                    if quality>best[0]:best=(quality,xy,angle+dh)
    return best


def clipped_target(image, calibration_q, camera_for_pose):
    mask=fixture(image).astype(np.uint8)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    contour=max(contours,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(contour)
    clipped=sum((x<=1,y<=1,x+w>=image.shape[1]-1,y+h>=image.shape[0]-1))
    if clipped!=1 or cv2.contourArea(contour)<1500:return None
    fits=[_match(contour,mask.shape,camera_for_pose(q)) for q in (calibration_q,HOME)]
    fits=sorted([f for f in fits if f is not None],key=lambda f:-f[0])
    if not fits or fits[0][0]<.88:return None
    if len(fits)>1 and fits[0][0]-fits[1][0]<.035 and np.linalg.norm(fits[0][1]-fits[1][1])>.012:
        return None
    return fits[0][1:]
