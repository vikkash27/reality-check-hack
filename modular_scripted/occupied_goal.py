"""Visible goal-seat occupancy for partly hidden, family-consistent nuts."""
import cv2
import numpy as np

from .generic_skills import POCKET_DEPTH
from .goal_assignment import Part, SEATS, _fit_rays
from .nut_rim import SEATED_NUTS
from .optical_perception import _project_fixture, _ray


def occupied_nut_goal(views, name, *, diagnostics=None):
    """Require visible registered seat and a common nut top annulus in 3 views."""
    from .instance_clause import Instance

    report = {} if diagnostics is None else diagnostics
    report.update(name=name, hypotheses=[], per_view_best={})
    if name not in SEATED_NUTS:
        report['abstention']='unsupported_family'
        return None
    seat='hex_m'+name.split('_m')[1]
    thickness, half_width, bore = SEATED_NUTS[name]
    mouth=np.asarray(SEATS[seat]);top=mouth[2]-POCKET_DEPTH[seat]+thickness
    center=mouth.copy();center[2]=top-thickness/2
    keypoint=4+list(SEATS).index(seat)
    rows=[]
    for role in ('wrist','left','right'):
        view=views.get(role,{})
        camera=view.get('camera_from_fixture');points=view.get('fixture_keypoints')
        if camera is None or points is None or np.shape(points)!=(14,3):
            report['abstention']='seat_not_visually_registered';return None
        projected=_project_fixture(mouth,camera)
        if points[keypoint][2]<.5 or np.linalg.norm(np.asarray(points[keypoint][:2])-projected)>6.:
            report['abstention']='seat_landmark_not_supported';return None
        detections=[(index,d) for index,d in enumerate(view.get('detections',()))
                    if d['class_name'].startswith('nut_') and d['confidence']>=.35]
        if not detections:
            report['abstention']='nut_family_not_visible_in_goal';return None
        rows.append((role,camera,detections))
    angles=np.arange(6)*np.pi/3
    opening=np.arange(24)*2*np.pi/24
    hypotheses=[]
    for yaw in np.arange(0,60,5)*np.pi/180:
        outline=np.column_stack((np.cos(angles+yaw),np.sin(angles+yaw)))*(half_width/np.cos(np.pi/6))
        outer=np.column_stack((outline+mouth[:2],np.full(6,top)))
        inner=np.column_stack((np.column_stack((np.cos(opening),np.sin(opening)))*bore+mouth[:2],np.full(24,top)))
        selected=[];supports=[]
        for role,camera,detections in rows:
            expected=np.zeros((360,640),np.uint8)
            pixels=_project_fixture(outer,camera);hole=_project_fixture(inner,camera)
            if np.any(pixels.min(0)<3) or np.any(pixels.max(0)>[637,357]):break
            cv2.fillConvexPoly(expected,np.rint(pixels).astype(np.int32),1)
            cv2.fillConvexPoly(expected,np.rint(hole).astype(np.int32),0)
            annulus=expected.copy()
            # At oblique incidence the side wall dominates the visible mask.
            # Project only material above the calibrated pocket mouth; hidden
            # nut depth must not be mistaken for an enlarged diameter.
            bottom=outer.copy();bottom[:,2]=mouth[2]
            body=_project_fixture(np.vstack((outer,bottom)),camera)
            cv2.fillConvexPoly(expected,cv2.convexHull(np.rint(body).astype(np.int32)),1)
            area=int(expected.sum())
            if area<12:break
            candidates=[]
            for index,detection in detections:
                mask=np.asarray(detection['mask'],dtype=bool)
                overlap=int(np.count_nonzero(mask & (expected>0)))
                coverage=overlap/area;precision=overlap/max(1,int(mask.sum()))
                annulus_coverage=np.count_nonzero(mask & (annulus>0))/max(1,int(annulus.sum()))
                previous=report['per_view_best'].get(role,{"coverage":0})
                if coverage>previous['coverage']:
                    report['per_view_best'][role]=dict(coverage=coverage,precision=precision,detected_class=detection['class_name'])
                if coverage>=.55 and precision>=.35 and (role!='wrist' or annulus_coverage>=.7):
                    candidates.append((coverage+.25*precision,index,detection,coverage,precision))
            candidates.sort(key=lambda row:-row[0])
            if not candidates or (len(candidates)>1 and candidates[0][0]-candidates[1][0]<.1):break
            _,index,detection,coverage,precision=candidates[0]
            yy,xx=np.nonzero(detection['mask']);uv=np.array([xx.mean(),yy.mean()]);eye,ray=_ray(uv,camera)
            selected.append(dict(role=role,index=index,detection=detection,camera=camera,
                                 ray=(eye,ray),uv=uv))
            supports.append(dict(role=role,detected_class=detection['class_name'],coverage=coverage,precision=precision))
        if len(selected)==3:
            measured=_fit_rays([(r['ray'][0],r['ray'][1],r['detection']['confidence'],r['camera'],r['detection']['mask']) for r in selected])
            if (measured is None or measured[1].max()>.006
                    or np.linalg.norm(measured[0][:2]-mouth[:2])>.012
                    or abs(measured[0][2]-center[2])>.020
                    or sum(r['detection']['confidence']>=.6 for r in selected)<2):
                continue
            hypotheses.append((min(s['coverage'] for s in supports),selected,supports))
    if not hypotheses:
        report['abstention']='no_common_visible_top_annulus';return None
    hypotheses.sort(key=lambda h:-h[0]);score,selected,supports=hypotheses[0]
    report.update(seat=seat,center=center.tolist(),views=supports)
    rays=[(r['ray'][0],r['ray'][1],r['detection']['confidence'],r['camera'],r['detection']['mask']) for r in selected]
    return Instance(name,Part(center,min(.8,float(score)),rays),tuple(selected))
