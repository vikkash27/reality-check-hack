"""A goal-conditioned pick-and-place policy for the printed fastener kit."""
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
from rc_sdk.policy import Policy
from scipy.spatial.transform import Rotation

from .geometry import HOME, chain, heading, inverse, wrist_camera
from .perception import Fixture, View, decode, find_parts, gray_parts


def requests(instruction):
    text = instruction.lower()
    jobs = []
    for m in re.finditer(r'\b(bolts?|washers?|nuts?)\b',text):
        kind = m[0].rstrip('s')
        # A second reference to the same object ("smaller of the two bolts") is common.
        if kind not in jobs:
            jobs.append(kind)
        if m[0].endswith('s') and re.search(r'\b(both|two|all)\s+(?:\w+\s+)?'+m[0],text) and not re.search(r'of the (?:two|three)',text):
            jobs.append(kind)
    return jobs


def nearest_angle(yaw, ref, period):
    return ref + (yaw-ref+period/2)%period-period/2


class FastenerPolicy(Policy):
    def load(self):
        root = Path(os.environ.get('RC_WEIGHTS_DIR','/weights'))
        self.cell, self.spec, self.catalog = [json.loads((root/name).read_text()) for name in
                                              ('cell.json','fixture.json','parts.json')]
        self.episode = None
        self.previous = None
        cv2.setNumThreads(1)

    def observe(self):
        pro = self.obs['proprio']
        return wrist_camera(pro,self.cell['cameras']['wrist']['fovy']), decode(self.obs['images']['wrist'])

    def move(self, pos, rot, grip, settle=4, speed=.041):
        q = inverse(np.asarray(pos),rot,self.command)
        yield q, float(grip), settle, speed

    def mode(self, kind):
        if 'tray' in self.text and not any(w in self.text for w in ('pocket','hole','bore')):
            return 'tray'
        if 'tray' in self.text and len(set(self.jobs))>1:
            # Mixed instructions associate each source with its own following clause.
            clause = re.split(r'\b(?:then|and)\b',self.text)
            if any(kind in line and 'tray' in line and 'near' not in line for line in clause):
                return 'tray'
        return {'bolt':'bore','nut':'hex','washer':'bore'}[kind]

    def scan(self, scene, yaw, height):
        rot=heading(yaw)
        cam=wrist_camera({'ee_pos':np.array([0.,0.,height]),'ee_quat':np.roll(Rotation.from_matrix(rot).as_quat(),1)},
                         self.cell['cameras']['wrist']['fovy'])
        offset=cam.on_plane([319.5,128],self.fixture.z+.02)[0,:2]
        yield from self.move([*(scene-offset),height],rot,1.,3)

    def aim(self):
        cam = self.fixture.sides['right']
        current,goal=self.initial['right'],self.goals['right']
        mask=gray_parts(current)*(cv2.absdiff(current,goal).max(2)>24)
        cs,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        centres=[]
        for c in cs:
            if not 15<cv2.contourArea(c)<2500:
                continue
            x,y=cam.on_plane(np.mean(c[:,0,:],axis=0),self.fixture.z+.022)[0,:2]
            if .33<x<1.01 and -.58<y<.39 and np.linalg.norm([x-self.fixture.pose[0],y-self.fixture.pose[1]])>.10:
                centres.append([x,y])
        return np.median(centres,axis=0) if centres else self.fixture.pose[:2]+[.03,-.24]

    def survey(self, centre, retry):
        views = [self.observe()]
        for yaw,h in [(np.pi-.57,.235),(np.pi+.70,.265)]:
            yield from self.scan(centre,yaw+retry*.22,h+min(retry,2)*.018)
            views.append(self.observe())
        self.fixture.fit(views)
        masks=[View(c,gray_parts(im)) for c,im in views]
        return find_parts(masks,self.catalog,set(self.jobs),self.fixture,self.initial,self.goals)

    def select(self, parts, kind):
        mode=self.mode(kind)
        reported, scores = self.fixture.goal_seat(kind,self.initial,self.goals)
        candidates=[]
        matching=[s for s in self.fixture.seats if s.startswith(mode)]
        for p in parts:
            if p.kind!=kind or any(np.linalg.norm(p.centre[:2]-old)<.037 for old in self.finished):
                continue
            seat='tray' if mode=='tray' else mode+'_'+p.size.lower()
            if seat not in self.fixture.seats:
                if kind!='washer' or not matching:
                    continue
                seat=max(matching,key=scores.get) if all(k in scores for k in matching) else min(matching,key=lambda s:abs(int(s[6:])-int(p.size[1:])))
            other = [o.error for o in parts if o.kind != kind and np.linalg.norm(o.centre[:2]-p.centre[:2])<.032]
            cost=p.error - 2.7*p.change + 2*max(0.,p.error-min(other,default=p.error))
            if self.expected is not None:
                expected_size, expected_xy = self.expected
                if p.size != expected_size:
                    continue
                cost += 22 * np.linalg.norm(p.centre[:2] - expected_xy)
            if seat==reported:
                cost-=min(2.,3*scores[seat])
            if re.search(r'\b'+p.size.lower()+r'\b',self.text):
                cost-=2.
            if kind=='bolt':
                size=int(p.size[1:])
                if re.search(r'small|short',self.text):
                    cost+=size*.048
                elif re.search(r'large|long|big',self.text):
                    cost-=size*.048
            candidates.append((cost,p,seat))
        if not candidates:
            return None
        _,p,seat=min(candidates,key=lambda row:row[0])
        return p,seat

    def tip_over(self, part):
        # A sideways sweep against the upper half exposes a bolt head or lays a nut flat.
        centre=part.centre[:2]
        away=centre-self.fixture.pose[:2]
        away/=max(np.linalg.norm(away),.01)
        if part.kind=='nut':
            direction=part.axis[:2].copy()
            direction*=1 if direction@away>0 else -1
            direction/=max(np.linalg.norm(direction),.01)
        else:
            direction=np.array([-away[1],away[0]])
        if np.linalg.norm(centre-self.fixture.pose[:2])<.23:
            direction=direction+.35*away
            direction/=np.linalg.norm(direction)
        # The approach stays outside the block. A single closed pad pushes tangentially.
        yaw=np.arctan2(direction[1],direction[0])
        rot=heading(nearest_angle(yaw,np.pi,np.pi))
        start=centre-.060*direction
        height=self.fixture.z+.137+max(.012,part.centre[2]-self.fixture.z)*.90
        yield from self.move([*start,height+.12],rot,0.)
        yield from self.move([*start,height],rot,0.,8,.02)
        end=centre+.064*direction
        yield from self.move([*end,height],rot,0.,6,.012)
        yield from self.move([*end,height+.15],rot,1.,8,.02)
        return centre+.043*direction

    def motions(self, part, seat, attempt):
        z=self.fixture.z
        dim=part.dims
        axis=part.axis.copy()
        centre=part.centre.copy()
        upright=abs(axis[2])>.80
        angle=np.arctan2(axis[1],axis[0])
        _,cur,*_=chain(self.command)
        ref=np.arctan2(cur[1,0],cur[0,0])
        if part.kind=='bolt':
            width=dim['diameter']
            length=dim['length']+dim['head_height']
            # Pinch the head for insertion so the shank remains clear of the fixture.
            along=length/2-dim['head_height']*.6 if seat!='tray' and not upright else -.10*length
            at=centre+along*axis
            if seat!='tray' and not upright:
                width=dim['across_flats']
            if upright and abs(axis[2])>.98:
                angle=self.fixture.pose[2]+np.pi/2
        elif part.kind=='nut':
            width=dim['across_flats']
            at=centre.copy()
            angle=part.yaw+np.pi/2 if upright else angle+np.pi/2
            if not upright:
                width=dim['thickness']
        else:
            width=dim['outer_diameter']
            at=centre.copy()
            angle=self.fixture.pose[2]
        yaw=nearest_angle(angle,ref,np.pi)
        grasp=heading(yaw)
        # At grasp widths the end of the 2F-140 pad is ~135 mm beyond the API palm.
        pad_end=.138 - .10*width
        palm=at.copy()
        palm[2]=max(z+pad_end-.001,at[2]+.107)
        if attempt:
            palm[2]-=min(attempt,2)*.001
        offset=grasp.T@(centre-palm)
        preshape=min(1.,.16+(width+.022)/.145)
        hover=palm.copy(); hover[2]=max(z+.31,palm[2]+.085)
        yield from self.move(hover,grasp,preshape)
        yield from self.move(palm,grasp,preshape,5,.024)
        yield from self.move(palm,grasp,0.,12,.024)
        carry=hover.copy(); carry[2]=max(.095,palm[2]+.19)
        yield from self.move(carry,grasp,0.,4,.029)
        if self.obs['proprio']['gripper']<.105:
            return False
        dest=self.fixture.seat(seat)
        top=z+.115
        if seat=='tray':
            target_rot=heading(nearest_angle(self.fixture.pose[2]+np.pi/2,yaw,np.pi))
            target_z=z+max(.029,centre[2]-z+.014)
        elif part.kind=='nut' and upright:
            flat=self.fixture.pose[2]+np.pi/2
            turn=nearest_angle(flat,part.yaw,np.pi/3)-part.yaw
            target_rot=heading(yaw+turn)
            target_z=top+dim['thickness']/2+.004
        elif part.kind=='washer':
            target_rot=grasp
            target_z=top+dim['thickness']/2+.004
        else:
            # Align the held part axis to the seat. Try headings around the seat
            # and keep the reachable one with wrist clearance and the shortest joint move.
            axis_world=axis if part.kind=='bolt' or axis[2]>=0 else -axis
            if part.kind=='bolt' and abs(axis[2])<.45:
                # The head settles between the parallel pads with the shaft along tool x.
                sign=1 if axis@grasp[:,0]>0 else -1
                axis_world=sign*grasp[:,0]
                offset=np.array([-sign*along,0.,pad_end+.0005])
            turn_axis=np.cross(axis_world,[0.,0.,1.])
            a=np.linalg.norm(turn_axis)
            if a<1e-6:
                turn_axis=grasp[:,1]
            else:
                turn_axis/=a
            turn=Rotation.from_rotvec(turn_axis*np.arccos(np.clip(axis_world[2],-1,1))).as_matrix()
            aligned=turn@grasp
            if part.kind=='bolt':
                target_z=top+length/2-min(.014,dim['length']*.22)
            else:
                target_z=top+dim['thickness']/2+.009
            choices=[]
            for ang in np.arange(8)*np.pi/4:
                rot=Rotation.from_euler('z',ang).as_matrix()@aligned
                pos=np.r_[dest,target_z]-rot@offset
                q=inverse(pos,rot,self.command)
                reached,r,pivots,_=chain(q)
                error=np.linalg.norm(pos-reached)+.2*np.linalg.norm(r-rot)
                clearance=pivots[3:6,2].min()-z
                choices.append((100*error+50*max(0.,.085-clearance)+np.linalg.norm(q-self.command),rot))
            target_rot=min(choices,key=lambda x:x[0])[1]
        release=np.r_[dest,target_z]-target_rot@offset
        # Reorient high above the pickup before moving over the block.
        staging=carry.copy(); staging[2]=max(.205,release[2]+.13)
        yield from self.move(staging,target_rot,0.,4,.029)
        above=release.copy();above[2]=max(release[2]+.085,.12)
        yield from self.move(above,target_rot,0.,4,.036)
        if seat.startswith('bore') and part.kind=='bolt':
            # End the long transfer above the bore. Separate vertical segments keep the tip
            # on the bore axis through contact even though joint-space interpolation is curved.
            for dz in (.045,.018,0.):
                yield from self.move(release+[0.,0.,dz],target_rot,0.,8,.014)
        else:
            yield from self.move(release,target_rot,0.,8,.018)
        yield from self.move(release,target_rot,1.,11,.018)
        yield from self.move(above,target_rot,1.,4,.025)
        return True

    def run(self):
        self.jobs=requests(self.text)
        if not self.jobs:
            return
        self.fixture=Fixture(self.cell,self.spec)
        self.initial={k:decode(self.obs['images'][k]) for k in ('left','right')}
        self.goals={k:decode(self.obs['goal'][k]) for k in ('left','right')}
        self.fixture.fit([self.observe()])
        self.fixture.calibrate(self.goals)
        centre=self.aim()
        self.finished=[]
        for kind in self.jobs:
            self.expected=None
            for attempt in range(4):
                parts=yield from self.survey(centre,attempt)
                selected=self.select(parts,kind)
                if selected is None:
                    continue
                part,seat=selected
                self.expected = part.size, part.centre[:2]
                needs_flat = ((part.kind=='bolt' and abs(part.axis[2])>.50) or
                              (part.kind=='nut' and abs(part.axis[2])<.75))
                if seat!='tray' and needs_flat and attempt<3:
                    centre=yield from self.tip_over(part)
                    self.expected=part.size, centre
                    continue
                if (yield from self.motions(part,seat,attempt)):
                    self.finished.append(part.centre[:2])
                    break
                centre=part.centre[:2]

    def act(self,obs):
        key=(obs['episode_id'],obs['step'])
        if self.episode!=key[0] or (key[1]==0 and self.previous!=key):
            self.episode=key[0]
            self.previous=None
            self.responses={}
            self.text=obs['instruction'].lower()
            self.command=HOME.copy() if key[1]==0 else np.array(obs['proprio']['joint_pos'])
            self.plan=self.run()
            self.pending=[]
            self.ended=False
        if key[1] in self.responses:
            return self.responses[key[1]]
        self.obs=obs
        if not self.pending and not self.ended:
            try:
                q,g,settle,speed=next(self.plan)
                n=int(np.ceil(np.max(abs(q-self.command))/speed))
                delta=(q-self.command)/max(n,1)
                self.pending=[(delta,g)]*n+[(np.zeros(6),g)]*settle
            except StopIteration:
                self.ended=True
        chunk=self.pending[:16] or [(np.zeros(6),1.)]*16
        self.pending=self.pending[16:]
        actions=[]
        for delta,g in chunk:
            self.command+=delta
            actions.append({'type':'joint_delta','values':delta.tolist(),'gripper':g})
        response={'type':'action_chunk','actions':actions}
        self.previous=key
        self.responses[key[1]]=response
        return response
