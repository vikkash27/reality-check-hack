"""Independent, renderer-backed MuJoCo comparison of wire-only learned policies."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import importlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from rc_engine import schema
from rc_engine.tasks import builtin_catalog
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

FOLDER = Path(__file__).resolve().parent
FROZEN = "2d60788f63582d63eeb9604e3d7c3fa94b3057c6dc56d5ea527387519ed2684e"


def digest(data):
    return sha256(data).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True)+"\n")
    temp.replace(path)


def image_frame(wire):
    frame = Image.new("RGB", (540,226),"white")
    ImageDraw.Draw(frame).text((3,1),f"Step {wire['step']} | current / goal | wrist / left / right", fill="black")
    for i, phase in enumerate(("images","goal")):
        for j, view in enumerate(("wrist","left","right")):
            with Image.open(BytesIO(base64.b64decode(wire[phase][view]))) as tile:
                frame.paste(tile.resize((180,101)),(180*j,17+101*i))
    return frame


def observation(env, episode):
    env.render = True
    wire = schema.encode_obs(env.spec, env.step_count, env._obs(), 90)
    env.render = False
    wire["episode_id"] = episode
    return wire


def geom_contacts(env):
    def name(g):
        return mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or f"geom_{g}"
    return sorted({tuple(sorted((name(row.geom1), name(row.geom2)))) for row in env.data.contact})


def run_case(arguments):
    case, definition, source, weights, entry, folder, identity = arguments
    out = folder/case["id"]
    out.mkdir(exist_ok=True)
    report = out/"summary.json"
    if report.exists():
        loaded = json.loads(report.read_text())
        if loaded["identity"] != identity:
            raise RuntimeError("Immutable case output belongs to a different candidate")
        return loaded
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    sys.path.insert(0,str(source))
    module, symbol = entry.split(":")
    klass = getattr(importlib.import_module(module),symbol)
    if not Path(sys.modules[module].__file__).resolve().is_relative_to(source):
        raise RuntimeError("Selected policy module resolved outside the specified source tree")
    started = perf_counter()
    policy = klass()
    if hasattr(policy,"load"):
        policy.load()
    startup = perf_counter()-started
    env = TabletopEnv(TableTask.from_json(definition)) if definition else builtin_catalog().make(case["task"])
    env.render = True
    env.configure_episode("three_view",1200,None)
    log, frames = [], []
    calls, act_total, steps, next_frame = [], 0., 0, 0
    limits, holds = Counter(), Counter()
    contacts, wrong_contacts, violations, peaks = {}, {}, set(), {}
    last_gripper = 1.
    try:
        env.reset(case["seed"], options={"profile":"public","room":case["room"]})
        if not env.enforce_safety_stop:
            raise RuntimeError("Native safety stop was not enabled")
        reset = env.state_hash()
        wire = observation(env,case["id"])
        instruction = wire["instruction"]
        reset_wire = digest(json.dumps(wire,sort_keys=True).encode())
        cameras = {key:{k:digest(base64.b64decode(v)) for k,v in wire[key].items()} for key in ("images","goal")}
        goal_names = {g.part for g in env.task.goals}
        start = {n:env.part_pose(n)[0].copy() for n in goal_names}
        highest = dict.fromkeys(goal_names,0.)
        result = None
        stop_stage = None
        while result is None or not result.done:
            if env.step_count >= next_frame:
                frames.append(image_frame(wire))
                next_frame = env.step_count+32
            before = perf_counter()
            packet = policy.act(wire)
            seconds = perf_counter()-before
            calls.append(seconds)
            act_total += seconds
            if act_total >= 60:
                break
            diag = policy.diagnostics() if hasattr(policy,"diagnostics") else {}
            stage = diag.get("stage","learned") if isinstance(diag,dict) else "learned"
            try:
                parsed = schema.parse_action(packet)
                wire_rows = packet["actions"] if packet["type"] == "action_chunk" else [packet]
            except (schema.ProtocolViolation, ValueError, TypeError):
                holds["invalid_responses"] += 1
                parsed = [schema.JointDelta((0.,)*6,last_gripper)]
                wire_rows = [{"values":[0.]*6,"gripper":last_gripper}]
            log.append(dict(kind="packet",step=env.step_count,policy_stage=stage,packet=packet))
            for action, row in zip(parsed,wire_rows):
                raw = np.asarray(row["values"],float)
                limits["wire_joint_clamped_steps"] += int(np.any(raw!=np.asarray(action.values)))
                limits["wire_gripper_clamped_steps"] += int(action.gripper!=row["gripper"])
                prev_target = env.target.copy()
                proposed = prev_target+action.values
                bounds = env.ctrl_range[:6]
                limits["joint_target_clamped_steps"] += int(np.any(np.clip(proposed,bounds[:,0],bounds[:,1])!=proposed))
                last_gripper = action.gripper
                result = env.step(action)
                steps = env.step_count
                touching = env._contact_parts()
                limits.update(result.limits["speed_scaled"])
                holds["zero_delta_steps"] += int(not np.any(action.values))
                for n in touching:
                    (contacts if n in goal_names else wrong_contacts).setdefault(n,steps)
                positions = {n:env.part_pose(n)[0].tolist() for n in goal_names}
                for n,q in positions.items():
                    highest[n] = max(highest[n], (q[2]-start[n][2])*1000)
                violations.update(env.last_eval.violations)
                for name,value in env.safety_peaks.items():
                    if value > peaks.get(name,{}).get("value",-1):
                        peaks[name] = dict(value=float(value),step=steps,stage=stage)
                log.append(dict(kind="step",step=steps,positions=positions,touching=sorted(touching),
                                applied_joint_delta=(env.target-prev_target).tolist(),gripper=last_gripper,
                                ee=env.data.site_xpos[env.tip].tolist(),safety_peaks=dict(env.safety_peaks)))
                if result.done:
                    stop_stage = stage
                    break
            wire = observation(env,case["id"])
        frames.append(image_frame(wire))
        frames[0].save(out/"six-views.gif",save_all=True,append_images=frames[1:],duration=170,loop=0)
        with gzip.open(out/"trace.jsonl.gz","wt") as stream:
            for rec in log:
                stream.write(json.dumps(rec,separators=(",",":"))+"\n")
        ev = env.last_eval
        summary = dict(case=case,identity=identity,source_entry=entry,instruction=instruction,
            initial_state_sha256=reset,initial_wire_sha256=reset_wire,initial_cameras=cameras,
            terminal_state_sha256=env.state_hash(),settled_complete=bool(result and result.success),
            score=float(result.score) if result else 0.,steps=steps,stop=env.protective_stop,
            ending=("budget" if act_total>=60 else "protective_stop" if env.protective_stop else
                    "settled" if result and result.success else "step_limit"),terminal_stage=stop_stage,
            first_requested_contacts=contacts,wrong_contacts=wrong_contacts,
            any_decoy_violations=sorted(violations),max_lift_mm=highest,
            goals=[dict(name=g.goal.part,seat=g.goal.seat,on=g.goal.on,met=g.met,released=g.released,
                        at_rest=g.at_rest,pose_ok=g.pose_ok,wrong_seat=g.wrong_seat) for g in ev.goals] if ev else [],
            stop_contact_geometries=geom_contacts(env) if env.protective_stop else [],
            safety=peaks,action_limits=dict(limits),holds=dict(holds),act_s=act_total,
            act_p95_ms=1000*float(np.percentile(calls,95)),calls=len(calls),load_s=startup,
            wall_s=perf_counter()-started,replay="six-views.gif",trace="trace.jsonl.gz")
        write_json(report,summary)
        print(f"{case['id']} settled={summary['settled_complete']} contact={contacts} stop={summary['stop']}",flush=True)
        return summary
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--entry",required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--output",type=Path,default=FOLDER.parents[3]/".local/washer-iteration/panel")
    p.add_argument("--cases",nargs="+",help="IDs to execute when sharding an otherwise locked panel")
    a=p.parse_args()
    source,weights=a.source.resolve(),a.weights.resolve()
    suite_path=Path(os.environ.get("RC_PANEL_SUITE",FOLDER.parents[3]/".local/washer-iteration/panel/suite.json"))
    if digest(suite_path.read_bytes()) != FROZEN: raise ValueError("Case set changed")
    suite=json.loads(suite_path.read_text())
    pack=Path(os.environ["RC_PANEL_PACK"])
    if (pack/"PUBLISHED_FROM").read_text().strip()!=suite["pack"]:raise ValueError("Wrong native pack")
    source_files={str(f.relative_to(source)):digest(f.read_bytes()) for f in sorted(source.rglob("*.py"))}
    weight_files={str(f.relative_to(weights)):digest(f.read_bytes()) for f in sorted(weights.rglob("*")) if f.is_file() and "__pycache__" not in f.parts}
    ident=dict(source_files=source_files,weight_files=weight_files,entry=a.entry,suite_sha256=FROZEN,
               runner_sha256=digest(Path(__file__).read_bytes()),pack=suite["pack"])
    identity=digest(json.dumps(ident,sort_keys=True).encode())
    folder=(a.output/a.label).resolve()
    folder.mkdir(parents=True,exist_ok=True)
    pre=folder/"pin.json"
    if pre.exists():
        if json.loads(pre.read_text())["identity"]!=identity:raise ValueError("Label already pinned to other artifacts")
    else:
        write_json(pre,dict(identity=identity,frozen_utc=datetime.now(timezone.utc).isoformat(),**ident))
    definitions={d["task_id"]:d for d in suite["authored"]}
    cases=[c for c in suite["cases"] if not a.cases or c["id"] in a.cases]
    if a.cases and len(set(a.cases))!=len(cases): raise ValueError("Unknown case ID")
    args=[(c,definitions.get(c["task"]),source,weights,a.entry,folder,identity) for c in cases]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run_case,args))
    from summarize import summarize
    write_json(folder/"aggregate.json",summarize(folder))



if __name__=="__main__":
    main()
