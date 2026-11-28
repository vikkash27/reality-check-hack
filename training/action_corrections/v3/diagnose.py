"""Reproduce a first dev failure and its matched successful teacher with physical journals."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask,TabletopEnv
from ..panel import cases
from ..v2.model import FeedbackPolicy


def trace(case,policy):
    env=TabletopEnv(TableTask.from_pack(case['spec']))
    rows=[]
    initial=None
    try:
        env.configure_episode('three_view',1200,None)
        env.render=True
        env.reset(case['seed'],options={'profile':'public','room':case['room']})
        initial=env.state_hash()
        start=env.part_pose('part')[0].copy()
        maximum_lift=0.
        first_contact=None
        while True:
            wire=schema.encode_obs(env.spec,env.step_count,env._obs(),90)|dict(episode_id='diagnostic')
            reply=policy.act(wire)
            phase=policy.diagnostics()
            for action in schema.parse_action(reply):
                before=env.target.copy()
                env.render=False
                result=env.step(action)
                contacts=[]
                for c in env.data.contact:
                    bodies=[mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_BODY,int(env.model.geom_bodyid[g])) for g in (c.geom1,c.geom2)]
                    if any('part' in str(b) or 'gripper' in str(b) or 'finger' in str(b) for b in bodies):contacts.append(bodies)
                part_contact='part' in env._contact_parts()
                if part_contact and first_contact is None:first_contact=env.step_count
                lift=float(env.part_pose('part')[0][2]-start[2])
                maximum_lift=max(maximum_lift,lift)
                rows.append(dict(step=env.step_count,phase=phase,applied=[*(env.target-before),action.gripper],
                    command=env.target.tolist(),q=env.data.qpos[:6].tolist(),ee=env.data.site_xpos[env.tip].tolist(),
                    part=env.part_pose('part')[0].tolist(),part_contact=part_contact,contacts=contacts,
                    max_command_tracking_error_rad=float(np.max(abs(env.target-env.data.qpos[:6]))),
                    lift_mm=1000*lift,force_peak_n=env.safety_peaks['tcp_force_n'],physics=env.state_hash()))
                if result.done:break
            if result.done:break
            env.render=True
        return dict(case=case,initial=initial,success=bool(result.success),score=float(result.score),
                    stop=env.protective_stop,first_part_contact=first_contact,max_lift_mm=1000*maximum_lift,
                    steps=env.step_count,rows=rows)
    finally:env.close()


def main():
    p=argparse.ArgumentParser()
    for name in ('source','calibration','model','output'):p.add_argument(name,type=Path)
    p.add_argument('--seed',type=int,default=7792101)
    args=p.parse_args()
    os.environ['RC_WEIGHTS_DIR']=str(args.calibration.resolve())
    sys.path.insert(0,str(args.source.resolve()))
    from transfer_dispatch.policy import TransferDispatchPolicy
    cv2.setNumThreads(1)
    case=next(c for c in cases('dev') if c['seed']==args.seed)
    teacher=TransferDispatchPolicy();teacher.load()
    original=trace(case,teacher)
    learned=trace(case,FeedbackPolicy(args.model))
    if original['initial']!=learned['initial'] or not original['success']:raise ValueError('Matched teacher not successful')
    prior=np.array([-2.932028,-1.278959,-2.076159,-1.365526,1.570474,.615173307])
    for row in learned['rows']:
        following=prior+np.asarray(row['applied'][:6])
        if not np.allclose(following,row['command'],atol=1e-12,rtol=0):raise ValueError('Command accumulation mismatch')
        prior=np.asarray(row['command'])
    info=dict(teacher=original,learned=learned,
        first_command_difference_rad=float(np.max(abs(np.asarray(original['rows'][0]['applied'][:6])-learned['rows'][0]['applied'][:6]))),
        before_target_contact=learned['first_part_contact'] is None,
        max_tracking_error_rad=max(r['max_command_tracking_error_rad'] for r in learned['rows']))
    args.output.write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(dict(teacher_success=original['success'],teacher_lift_mm=original['max_lift_mm'],
        learned_stop=learned['stop'],learned_contact=learned['first_part_contact'],learned_lift_mm=learned['max_lift_mm'],
        tracking=info['max_tracking_error_rad'])),flush=True)


if __name__=='__main__':main()
