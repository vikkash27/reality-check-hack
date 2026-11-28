"""Acquire paired, independent demonstrations. Only the collector imports the teacher and simulator."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from random import Random

import cv2
import numpy as np
from PIL import Image
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from transfer_dispatch.policy import TransferDispatchPolicy


def image_six(wire):
    return np.array([np.asarray(Image.open(BytesIO(base64.b64decode(wire[k][v]))).convert("RGB")
                                .resize((96, 54), Image.Resampling.BILINEAR))
                     for k in ("images", "goal") for v in ("wrist", "left", "right")])


def sample(args):
    seed, output, only_scene = args
    path = output / (str(seed) + ".npz")
    if path.exists():
        return
    rng = Random(seed)
    kind = ("washer_m33", "bolt_m30x100", "nut_m30")[rng.choices(range(3), weights=(.76, .14, .10))[0]]
    name = kind.split("_")[0]
    room = rng.choice(("office","workshop","real_cell","industrial_bay"))
    instruction = f"Put the {name} in the tray."
    spec = dict(task_id="training", kind="tabletop", visibility="public", instructions=[instruction],
                parts=[dict(id="part", part=kind, spawn=dict(xy=[rng.uniform(.62,.78),rng.uniform(-.33,-.20)],
                     jitter=[.008,.008], pose="lying", yaw_deg=rng.uniform(-175,175)))],
                goals=[dict(part="part",seat="tray")])
    env = TabletopEnv(TableTask.from_pack(spec))
    try:
        cv2.setNumThreads(1)
        env.configure_episode("three_view",1200,None)
        env.reset(seed, options=dict(profile="public",room=room))
        if only_scene:
            env.render = True
            wire = schema.encode_obs(env.spec, 0, env._obs(), 90)
            xyz = env.part_pose("part")[0].copy()
            seat = np.r_[env.seats["tray"].xy, xyz[2]]
            uv = []
            for view in ("wrist", "left", "right"):
                cam = env.model.camera(view).id
                points = (np.stack([xyz, seat])-env.data.cam_xpos[cam]) @ env.data.cam_xmat[cam].reshape(3,3)
                f = 27 / np.tan(np.deg2rad(env.model.cam_fovy[cam])/2)
                uv.append(np.stack([48-f*points[:,0]/points[:,2], 27+f*points[:,1]/points[:,2]],axis=1))
            np.savez_compressed(path,image=image_six(wire),xy=np.stack([xyz,seat])[:,:2],
                                uv=uv,seed=seed,instruction=instruction,room=room)
            return
        policy = TransferDispatchPolicy()
        policy.load()
        first = env.state_hash()
        frames, states, ticks, caps, actions, commands, tags, pixel_labels = [], [], [], [], [], [], [], []
        source_xyz = env.part_pose("part")[0].copy()
        seat_xy = np.asarray(env.seats["tray"].xy)
        while env.step_count < 660:
            env.render = True
            wire = schema.encode_obs(env.spec, env.step_count, env._obs(), 90)
            wire["episode_id"] = "train"
            # Supervision projects the actual part onto all calibration-jittered cameras in each training frame.
            pos = env.part_pose("part")[0]
            views = []
            for view in ("wrist","left","right"):
                cam = env.model.camera(view).id
                rot = env.data.cam_xmat[cam].reshape(3,3)
                xyz = (pos-env.data.cam_xpos[cam]) @ rot
                f = 27 / np.tan(np.deg2rad(env.model.cam_fovy[cam])/2)
                uv = [48+f*xyz[0]/max(.001,-xyz[2]),27-f*xyz[1]/max(.001,-xyz[2])]
                views.append(uv)
            pixel_labels.append(views)
            frames.append(image_six(wire))
            states.append([*wire["proprio"]["joint_pos"],wire["proprio"]["gripper"],*wire["proprio"]["ee_pos"]])
            ticks.append(env.step_count)
            commands.append(env.target.copy())
            packet = policy.act(wire)
            tag = policy.diagnostics()["stage"]
            tags.append(tag)
            env.render = False
            for action in schema.parse_action(packet):
                prev = env.target.copy()
                result = env.step(action)
                actions.append([*(env.target-prev),action.gripper])
                if result.done:
                    break
            if result.done or tag in ("missing","abstain"):
                break
        np.savez_compressed(path, seed=seed, room=room, instruction=instruction, success=bool(result.success),
                initial_hash=first, tcp_force_n=env.safety_peaks["tcp_force_n"], source_xyz=source_xyz,
                seat_xy=seat_xy, image=np.asarray(frames), state=np.float32(states), uv=np.float32(pixel_labels),
                tick=ticks, command=np.float32(commands), action=np.float32(actions), tag=tags)
        print(seed,name,room,result.success,env.step_count,flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=160)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--only-scene",action="store_true")
    args = p.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Enable protective stops")
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(sample, [((49602000 if args.only_scene else 49502000)+i,args.out,args.only_scene) for i in range(args.count)]))
