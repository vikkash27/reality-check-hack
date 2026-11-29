"""Opt-in complementary coloured-rim detector using public current/goal RGB and camera calibration."""
import cv2
import numpy as np


def rims(mask, image, camera, near=None):
    from kinematics import TABLE_Z, on_plane
    contours, hierarchy = cv2.findContours(np.ascontiguousarray(mask,dtype=np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    chroma=np.ptp(image.astype(np.int16),axis=2)
    result=[]
    for i,outer in enumerate(contours):
        child=hierarchy[0][i][2]
        if child<0 or len(outer)<5 or cv2.contourArea(outer)<45:
            continue
        # Compare the independent boundaries in metric coordinates on the table plane.
        a=on_plane(outer[:,0,:],camera,TABLE_Z+.004)[:,:2].astype("float32")
        ((x,y),(d1,d2),_)=cv2.fitEllipse(a)
        if not (.033<min(d1,d2) and max(d1,d2)<.085 and min(d1,d2)/max(d1,d2)>.68):
            continue
        centre=np.array([x,y])
        if near is not None and np.linalg.norm(centre-near)>.080:
            continue
        while child>=0:
            hole=contours[child]
            child=hierarchy[0][child][0]
            if len(hole)<5 or cv2.contourArea(hole)<9:
                continue
            ratio=cv2.contourArea(hole)/cv2.contourArea(outer)
            if not .14<ratio<.56:
                continue
            b=on_plane(hole[:,0,:],camera,TABLE_Z+.004)[:,:2].astype("float32")
            (inner,hole_axes,_)=cv2.fitEllipse(b)
            offset=float(np.linalg.norm(centre-inner))
            if offset>.13*max(d1,d2) or min(hole_axes)/max(hole_axes)<.60:
                continue
            # The frozen detector handles neutral rings. Trigger this additional route only
            # on positive chromatic ring evidence, not an unrelated coloured spot in the hole.
            xx,yy,w,h=cv2.boundingRect(outer)
            ring=np.zeros((h,w),np.uint8)
            cv2.drawContours(ring,[(outer-(xx,yy)).astype("int32")],-1,1,-1)
            cv2.drawContours(ring,[(hole-(xx,yy)).astype("int32")],-1,0,-1)
            if ring.sum()<12 or np.median(chroma[yy:yy+h,xx:xx+w][ring>0])<52:
                continue
            cost=offset+abs(d1-d2)*.35+abs(.30-ratio)*.020
            if near is not None:
                cost+=.30*np.linalg.norm(centre-near)
            result.append((float(cost),centre))
    return result


def side_prior(current,goal,baseline):
    from kinematics import right_camera
    from vision import fixture
    # The goal-relative change isolates the requested part from stationary clutter.
    delta=np.abs(current.astype(np.int16)-goal.astype(np.int16)).max(axis=2)
    allowed=~fixture(current)&~fixture(goal)
    candidates=[]
    for threshold in (28,50,76):
        candidates.extend(rims((delta>threshold)&allowed,current,right_camera()))
    if candidates:
        return min(candidates,key=lambda item:item[0])[1],True
    return baseline(current,goal),False


def wrist_refine(image,proprio,prior,active,baseline):
    if not active:
        return baseline(image,proprio,prior)
    from kinematics import wrist_camera
    # Search for paired outer/inner boundaries independent of ring hue. Global brightness
    # and chroma thresholds provide alternatives around shadows and bright specular edges.
    value=image.max(axis=2)
    chroma=np.ptp(image.astype(np.int16),axis=2)
    camera=wrist_camera(proprio)
    candidates=[]
    for mask in (chroma>48,chroma>76,value>112,value>152,value>185):
        candidates.extend(rims(mask,image,camera,near=prior))
    return min(candidates,key=lambda item:item[0])[1] if candidates else baseline(image,proprio,prior)
