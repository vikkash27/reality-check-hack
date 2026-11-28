"""Evaluator-only pixel/registration and exact-action replay diagnostics."""
import base64
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

from probe import PROJECT, LEARNER, OUTPUT, arrays, digest, dump, error_report
from pure_policy import resized, features

VIEWS = ('wrist','left','right')
CAPTURE = (0,16,32,48,60)


def encoded(env):
    env.render = True
    wire = schema.encode_obs(env.spec,env.step_count,env._obs(),90)
    wire['episode_id'] = 'pure-development'
    env.render = False
    return wire


def sample(wire):
    images = []
    for phase in ('images','goal'):
        for view in VIEWS:
            image = Image.open(BytesIO(base64.b64decode(wire[phase][view]))).convert('RGB')
            images.append(resized(image))
    state = [[*wire['proprio']['joint_pos'],wire['proprio']['gripper']]]
    return np.array([images]),np.array(state)


def visibility(env,wire,arm):
    rows = []
    montage = Image.new('RGB',(960,500),'white')
    draw = ImageDraw.Draw(montage)
    draw.text((4,3),f'{arm} at step {env.step_count}. Red marks evaluator-labelled visible washer pixels.',fill='black')
    part_geoms = np.flatnonzero(np.isin(env.model.geom_bodyid, [env.part_body['part']]))
    for k,phase in enumerate(('images','goal')):
        data = env.data if phase == 'images' else env._goal_data
        for j,view in enumerate(VIEWS):
            renderer = env._renderer(640,360)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data,camera=view)
            segmentation = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            mask = np.isin(segmentation[:,:,0],part_geoms) & (segmentation[:,:,1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            yy,xx = np.nonzero(mask)
            occupancy = Image.fromarray(mask.astype(np.float32))
            tiny = np.array(occupancy.resize((192,108),Image.Resampling.BILINEAR).resize((40,24),Image.Resampling.BILINEAR))
            pooled = tiny.reshape(6,4,10,4).mean((1,3))
            rows.append(dict(phase=phase,view=view,visible_pixels=int(mask.sum()),
                bbox_xyxy=None if not len(xx) else [int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],
                native_area_fraction=float(mask.mean()), area_in_40x24_pixels=float(tiny.sum()),
                area_in_10x6_cells=float(pooled.sum()), peak_pooled_cell_target_fraction=float(pooled.max()),
                pooled_cells_above_one_percent=int(np.sum(pooled>.01))))
            image = Image.open(BytesIO(base64.b64decode(wire[phase][view]))).convert('RGB')
            rgb = np.array(image).astype(float)
            rgb[mask] = .4*rgb[mask] + .6*np.array([255.,35.,35.])
            image = Image.fromarray(rgb.astype(np.uint8))
            montage.paste(image.resize((320,180)),(j*320,24+k*220))
            reduced = np.array(Image.open(BytesIO(base64.b64decode(wire[phase][view]))).convert('RGB').resize((192,108),Image.Resampling.BILINEAR).resize((40,24),Image.Resampling.BILINEAR)).reshape(6,4,10,4,3).mean((1,3)).astype(np.uint8)
            montage.paste(Image.fromarray(reduced).resize((100,60),Image.Resampling.NEAREST),(j*320+216,24+k*220+148))
    path = OUTPUT / f'{arm}-{env.step_count:04d}-target-pixels.png'
    montage.save(path)
    return rows


def registration(env,wire):
    from vision import decode
    from washer import side_washer,ring_from_wrist
    from washer_rim import side_prior,wrist_refine
    from tray import detect_tray
    from parameters import load_parameters
    side,active = side_prior(decode(wire['images']['right']),decode(wire['goal']['right']),side_washer)
    true_xy = env.part_pose('part')[0][:2]
    wrist = None if side is None else wrist_refine(decode(wire['images']['wrist']),wire['proprio'],side,active,ring_from_wrist)
    config = load_parameters(Path(os.environ['RC_GEOMETRY_WEIGHTS']))
    tray = detect_tray(decode(wire['images']['right']),decode(wire['goal']['right']),
        goal_wrist=decode(wire['goal']['wrist']),goal_arm_q=config.goal_arm_q)
    tray_xy = np.asarray(env.seats['tray'].xy)
    return dict(true_source_xy_m=true_xy.tolist(),side_xy_m=None if side is None else side.tolist(),
        side_error_mm=None if side is None else float(np.linalg.norm(side-true_xy)*1000),
        wrist_xy_m=None if wrist is None else wrist.tolist(),
        wrist_error_mm=None if wrist is None else float(np.linalg.norm(wrist-true_xy)*1000),
        chromatic_rim=active,true_tray_xy_m=tray_xy.tolist(),
        registered_tray_xy_m=None if tray is None else tray[0].tolist(),
        tray_error_mm=None if tray is None else float(np.linalg.norm(tray[0]-tray_xy)*1000))


def replay(policy,teacher,weights):
    os.environ['RC_SAFETY_STOP']='enforce'
    cv2.setNumThreads(1)
    case=teacher['case']
    runs = {}
    snapshots = {}
    teacher_rows=teacher['rows']
    for arm in ('model','raw_model','teacher'):
        env=TabletopEnv(TableTask.from_pack(case['spec']))
        try:
            env.configure_episode('three_view',1200,None)
            env.render=False
            env.reset(case['seed'],options={'profile':'public','room':case['room']})
            initial=env.state_hash()
            rows=[]
            pixels=[]
            estimates=[]
            teacher_forced=[]
            goal_swaps=[]
            requested_contact=None
            start_z=env.part_pose('part')[0][2]
            max_lift=0.
            while True:
                step=env.step_count
                if arm in ('model','raw_model') or step in CAPTURE or (arm=='teacher' and step%4==0 and step<68):
                    wire=encoded(env)
                    if step in CAPTURE:
                        snapshots[(arm,step)]=wire
                        pixels.append(dict(step=step,views=visibility(env,wire,arm)))
                        estimates.append(dict(step=step,**registration(env,wire)))
                    if arm=='teacher' and step%4==0 and step+4<=len(teacher_rows) and step<68:
                        im,state=sample(wire)
                        raw,capped=arrays(policy,im,state,wire['instruction'])
                        label=np.array([[r['applied'] for r in teacher_rows[step:step+4]]])
                        teacher_forced.append(dict(step=step,raw_error=error_report(raw,label),
                            capped_error=error_report(capped,label),raw_joint_above_cap_fraction=float(np.mean(abs(raw[...,:6])>.018)),
                            expected_label=label[0].tolist(),raw_prediction=raw[0].tolist(),capped_prediction=capped[0].tolist()))
                if arm=='model':
                    packet=policy.act(wire)
                    commands=schema.parse_action(packet)
                elif arm=='raw_model':
                    images,state=sample(wire)
                    raw,_=arrays(policy,images,state,wire['instruction'])
                    packet=dict(type='action_chunk',actions=[dict(type='joint_delta',values=row[:6].tolist(),gripper=float(row[6])) for row in raw[0]])
                    commands=schema.parse_action(packet)
                else:
                    stored=teacher_rows[step]['applied']
                    commands=schema.parse_action(dict(type='joint_delta',values=stored[:6],gripper=stored[6]))
                for command in commands:
                    result=env.step(command)
                    position=env.part_pose('part')[0]
                    target_contact='part' in env._contact_parts()
                    if target_contact and requested_contact is None:
                        requested_contact=env.step_count
                    max_lift=max(max_lift,float(position[2]-start_z))
                    rows.append(dict(step=env.step_count,ee_world_m=env.data.site_xpos[env.tip].tolist(),
                        part_world_m=position.tolist(),q_target_rad=env.target.tolist(),gripper=command.gripper,
                        physics=env.state_hash(),contact=target_contact))
                    if result.done:
                        break
                if result.done:
                    break
            runs[arm]=dict(initial_hash=initial,initial_matches_archived_teacher=initial==teacher['initial'],
                success=result.success,score=result.score,steps=env.step_count,stop=env.protective_stop,
                first_contact=requested_contact,max_lift_mm=max_lift*1000,pixels=pixels,
                registration=estimates,teacher_forced=teacher_forced,trace=rows)
            dump(OUTPUT/f'{arm}-replay.json',runs[arm])
            print(arm,result.success,env.step_count,env.protective_stop,flush=True)
        finally:
            env.close()
    # Compare teacher/model current image content at the same step while keeping
    # the receiver's actual state, instruction and goal fixed.
    swaps=[]
    for step in CAPTURE:
        target=snapshots[('model',step)]
        source=snapshots[('teacher',step)]
        pixels,state=sample(target)
        alternate,_=sample(source)
        raw,base=arrays(policy,pixels,state,target['instruction'])
        for name,region in [('current',slice(0,3)),('goal',slice(3,6)),('both',slice(0,6))]:
            changed=pixels.copy()
            changed[:,region]=alternate[:,region]
            new_raw,new=arrays(policy,changed,state,target['instruction'])
            swaps.append(dict(step=step,exchanged=name,receiver='model',source='teacher',
                pixels_identical=bool(np.array_equal(changed,pixels)),
                raw_joint_max_change_rad=float(np.max(abs(new_raw[...,:6]-raw[...,:6]))),
                capped_joint_max_change_rad=float(np.max(abs(new[...,:6]-base[...,:6]))),
                gripper_max_change=float(np.max(abs(new[...,6]-base[...,6])))))
    dump(OUTPUT/'matched-trajectory-image-swaps.json',swaps)
    summary={arm:{key:run[key] for key in ('initial_hash','initial_matches_archived_teacher','success','score','steps','stop','first_contact','max_lift_mm')} for arm,run in runs.items()}
    summary['model_sha256']=digest(weights/'policy.npz')
    summary['pack']=(Path(os.environ['RC_ENGINE_DIR']).parent/'PUBLISHED_FROM').read_text().strip()
    dump(OUTPUT/'replay-summary.json',summary)
