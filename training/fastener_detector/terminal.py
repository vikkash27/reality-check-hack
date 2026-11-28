"""Paired practice trials with the identical adaptive motor executor."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

from .model import Detector
from .panel import ADAPTIVE_SHA, ALL_SEATS, CALIBRATION_SHA, PACK_SHA

CALIBRATION_FILES = {
    "config.json":"1b26003df8de81bf0759dc4ce33142e23464eaf5350ada084bf5274695da6ef5",
    "calibration.npz":"a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060",
}
ROOMS = ("office","workshop","industrial_bay","real_cell")
NEAR = "Put the nut nearer the tray in the tray."
FAR = "Place the nut farther from the tray into the tray."


def terminal_cases():
    for i in range(8):
        seed = 7684100+i
        room = ROOMS[i % len(ROOMS)]
        jitter = np.random.default_rng(seed)
        positions = ((.867+jitter.uniform(-.026,.026),-.095+jitter.uniform(-.012,.012)),
                     (.682+jitter.uniform(-.030,.031),-.287+jitter.uniform(-.024,.024)),
                     (.49,-.374))
        names = ("a","b","ring") if i%2==0 else ("b","a","ring")
        assets = ("nut_m30","nut_m30","washer_m33")
        parts = [dict(id=name,part=asset,spawn=dict(xy=xy,jitter=[.008,.010],
                      yaw_deg=float(jitter.uniform(-180,180)),yaw_jitter_deg=18,pose="lying"))
                 for name,asset,xy in zip(names,assets,positions)]
        for position,text in enumerate((NEAR,FAR)):
            desired = names[position]
            spec = dict(task_id="detector_terminal",kind="tabletop",visibility="public",
                        instructions=[text],parts=parts,ordered=False,
                        goals=[dict(part=desired,seat="tray")],
                        decoys=[dict(part=name,not_in=list(ALL_SEATS)) for name in names if name!=desired])
            yield seed,room,desired,spec
    for seed,room,task in [(7684150,"office","bolt_to_tray"),(7684151,"real_cell","bolt_and_nut_to_fixture")]:
        yield seed,room,None,task


def detector_overlay(detector, stock, rules=None):
    from fastener_goals.grounding import Candidate, _change, left_support
    from fixture.bolt_identity import footprint
    from kinematics import TABLE_Z,on_plane
    from spatial_tray import request
    from vision import decode
    from .calibrate import qualifies

    stats = []
    def inventory(obs,outlines=None):
        rows,camera = stock(obs,outlines=outlines)
        if obs["step"]!=0 or request(obs["instruction"]) is None:
            return rows,camera
        if sum(row.kind=="nut" and row.size in (24,30,36) for row in rows)>=2:
            return rows,camera
        begin = perf_counter()
        current = decode(obs["images"]["right"])
        detections = detector.detect({"right":cv2.cvtColor(current,cv2.COLOR_BGR2RGB)})["right"]
        diff = _change(current.astype(np.int16),decode(obs["goal"]["right"]).astype(np.int16))
        left = _change(decode(obs["images"]["left"]).astype(np.int16),decode(obs["goal"]["left"]).astype(np.int16))
        extra = []
        for found in detections:
            if (found.kind!="nut" or found.confidence<.72 or len(found.pixels)<28
                    or (rules is not None and not qualifies(vars(found),rules))):
                continue
            pixels = found.pixels
            points = on_plane(pixels,camera,TABLE_Z+found.height_m)[:,:2]
            xy = points.mean(0)
            if not (.34 < xy[0] < 1.02 and -.64 < xy[1] < .28):
                continue
            if any(row.kind=="nut" and np.linalg.norm(row.xy-xy)<.045 for row in rows+extra):
                continue
            width,length = footprint(points)
            if not (.012 < width < .10 and .019 < length < .12):
                continue
            estimate = min({24:36,30:46,36:55}.items(),key=lambda it:abs(it[1]-found.size_mm))[0]
            departure = float(diff[pixels[:,1],pixels[:,0]].mean())
            extra.append(Candidate("nut",estimate,xy,length,departure,left_support(left,xy),0.,pixels))
        stats.append(dict(detections=len(detections),extra=[p.summary() for p in extra],
                          time_ms=(perf_counter()-begin)*1000))
        return rows+extra,camera
    return inventory,stats


def observe(env):
    return schema.encode_obs(env.spec,env.step_count,env._obs(),90)|{"episode_id":"same-start"}


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def simulate(constructor,seed,room,desired,spec):
    env = TabletopEnv(spec if isinstance(spec,str) else TableTask.from_pack(spec))
    try:
        env.configure_episode("three_view",1200,None)
        env.render = True
        env.reset(seed,options={"profile":"public","room":room})
        policy = constructor()
        policy.load()
        obs = observe(env)
        key = dict(physics=env.state_hash(),wire=digest(obs))
        positions = {p.name:env.part_pose(p.name)[0].copy() for p in env.task.parts}
        for name in env.active_clutter:
            positions[name] = env.part_pose(name)[0].copy()
        goals = {g.part:g.seat for g in env.task.goals}
        if desired is not None:
            tray = np.asarray(env.seats["tray"].xy)
            order = sorted("ab",key=lambda name:np.linalg.norm(positions[name][:2]-tray))
            selector = 0 if obs["instruction"]==NEAR else 1
            if desired != order[selector]:
                raise ValueError(f"Wrong authored relative binding at {seed}")
        moved = dict.fromkeys(positions,0.)
        lift = dict.fromkeys(positions,0.)
        clamps = Counter()
        violations = set()
        first_contact = {}
        applied = sha256()
        timings = []
        planned = None
        while True:
            start = perf_counter()
            action = policy.act(obs)
            timings.append((perf_counter()-start)*1000)
            if sum(timings)>=60000:
                raise RuntimeError("Native cumulative act exceeded 60 seconds")
            if not env.step_count:
                planned = policy.diagnostics()
            for cmd in schema.parse_action(action):
                env.render = False
                target = env.target.copy()
                result = env.step(cmd)
                clamps.update(result.limits["speed_scaled"])
                applied.update(np.asarray([*(env.target-target),cmd.gripper],dtype="<f8").tobytes())
                for name in env._contact_parts():
                    first_contact.setdefault(name,env.step_count)
                for name,p in positions.items():
                    delta = env.part_pose(name)[0]-p
                    moved[name] = max(moved[name],float(np.linalg.norm(delta)))
                    lift[name] = max(lift[name],float(delta[2]))
                violations.update(env.last_eval.violations)
                if result.done:
                    break
            if result.done:
                break
            env.render = True
            obs = observe(env)
        settled = [dict(part=g.goal.part,seat=g.goal.seat,met=g.met,released=g.released,at_rest=g.at_rest)
                   for g in env.last_eval.goals]
        return dict(seed=seed,room=room,requested=desired,task=env.task.task_id,reset=key,goals=goals,
                    success=result.success,score=result.score,steps=env.step_count,hold=env.hold,
                    wrong_object=[n for n in moved if n not in goals and moved[n]>.01],
                    first_contact=first_contact,stop=env.protective_stop,
                    violations=sorted(violations),max_move_mm={n:1000*v for n,v in moved.items()},
                    final_goals=settled,max_lift_mm={n:1000*v for n,v in lift.items()},
                    safety_peaks=env.safety_peaks,clamps=dict(clamps),
                    initial=planned,final=policy.diagnostics(),native_act_s=sum(timings)/1000,
                    native_p95_ms=float(np.percentile(timings,95)),motion=applied.hexdigest())
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("pack",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--filter",type=Path)
    args=parser.parse_args()
    if os.environ.get("RC_SAFETY_STOP")!="enforce":
        raise ValueError("Set RC_SAFETY_STOP=enforce")
    if (args.pack/"PUBLISHED_FROM").read_text().strip()!=PACK_SHA:
        raise ValueError("Pack revision mismatch")
    for name,checksum in CALIBRATION_FILES.items():
        if sha256((args.calibration/name).read_bytes()).hexdigest()!=checksum:
            raise ValueError(f"Calibration mismatch: {name}")
    os.environ["RC_WEIGHTS_DIR"]=str(args.calibration.resolve())
    sys.path.insert(0,str(args.source.resolve()))
    from fastener_goals import grounding
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(2)
    module,name=json.loads((args.source/"manifest.json").read_text())["entry_point"].split(":")
    constructor=getattr(importlib.import_module(module),name)
    learned=Detector(args.checkpoint,"cpu")
    stock=grounding.inventory
    checkpoint=sha256(args.checkpoint.read_bytes()).hexdigest()
    calibration=json.loads(args.filter.read_text()) if args.filter else None
    if calibration and (calibration["split"]!="dev" or calibration["checkpoint"]!=checkpoint):
        raise ValueError("Post-filter provenance mismatch")
    overlay,stats=detector_overlay(learned,stock,calibration["rules"] if calibration else None)
    paired=[]
    report=dict(adaptive=ADAPTIVE_SHA,calibration=CALIBRATION_SHA,pack=PACK_SHA,
                detector=checkpoint,post_filter=calibration,paired=paired)
    started=perf_counter()
    for seed,room,desired,spec in terminal_cases():
        grounding.inventory=stock
        baseline=simulate(constructor,seed,room,desired,spec)
        grounding.inventory=overlay
        stats.clear()
        candidate=simulate(constructor,seed,room,desired,spec)
        candidate["proposal_fallback"]=list(stats)
        if baseline["reset"]!=candidate["reset"]:
            raise ValueError(f"Mismatched paired observations {seed} {desired}")
        paired.append(dict(seed=seed,room=room,request=desired,baseline=baseline,candidate=candidate))
        report["wall_s"]=perf_counter()-started
        print(seed,desired,baseline["success"],candidate["success"],len(stats),flush=True)
        tmp=args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        tmp.replace(args.out)


if __name__=="__main__":
    main()
