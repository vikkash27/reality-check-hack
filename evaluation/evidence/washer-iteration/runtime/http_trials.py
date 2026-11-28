"""Run a frozen SDK root on four published development cases with the unmodified official episode runner."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(job):
    name, ordinal, info, export, pack, patched_worker, output = job
    spec = importlib.util.spec_from_file_location("native_http_worker",patched_worker)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    make_environment = worker.make_environment
    instrument = {}
    def observe(case,definition):
        env = make_environment(case,definition)
        raw_reset, raw_step = env.reset,env.step
        def reset(seed,options=None):
            original=raw_reset(seed, options=options)
            if not env.enforce_safety_stop:
                raise ValueError("Native force protective stop disabled")
            instrument.clear()
            initial={g.part:env.part_pose(g.part)[0].copy() for g in env.task.goals}
            instrument.update(start=initial,initial=env.state_hash(),contact={},wrong_contact={},lift_mm=dict.fromkeys(initial,0.),history=[])
            return original
        def step(action):
            result=raw_step(action)
            parts=env._contact_parts()
            for n in parts:
                group="contact" if n in instrument["start"] else "wrong_contact"
                instrument[group].setdefault(n,env.step_count)
            poses={}
            for n,start in instrument["start"].items():
                xyz=env.part_pose(n)[0]
                instrument["lift_mm"][n]=max(instrument["lift_mm"][n],float(xyz[2]-start[2])*1000.)
                poses[n]=xyz.tolist()
            instrument["history"].append(dict(step=env.step_count,parts=sorted(parts),xyz=poses,
                ee=env.data.site_xpos[env.tip].tolist(),safety_peaks=dict(env.safety_peaks)))
            instrument.update(terminal=env.state_hash(),stop=env.protective_stop,safety=dict(env.safety_peaks),
                goals=[dict(part=g.goal.part,met=g.met,released=g.released,at_rest=g.at_rest,pose_ok=g.pose_ok)
                       for g in env.last_eval.goals],successful=bool(result.success))
            return result
        env.reset,env.step=reset,step
        return env
    worker.make_environment=observe
    original_case=info["case"]
    authored=original_case["spec"]
    task=authored["task_id"] if isinstance(authored,dict) else authored
    row=dict(task=task,seed=original_case["seed"],room=original_case["room"],ordinal=ordinal)
    protocol=dict(profile="public",camera_configuration="three_view",max_steps=1200,act_budget_s=60)
    result=worker.run_case(row,authored if isinstance(authored,dict) else None,pack,export/"source",export/"weights",protocol,image_every=24)
    directory=output/name
    directory.mkdir(exist_ok=True)
    (directory/"journal.jsonl.gz").write_bytes(result.pop("journal_gz"))
    with gzip.open(directory/"per-step-evaluator.jsonl.gz","wt") as stream:
        for record in instrument.pop("history"):
            stream.write(json.dumps(record,separators=(",",":"))+"\n")
    instrument.pop("start")
    result["native"]=instrument
    result["control_same_initial_physics"]=info["initial_hash"]==instrument["initial"]
    result["policy_seconds"]=result["scorer_result"]["policy_seconds"]
    result["clock"]="Organiser runner EpisodeResult.policy_seconds, cumulative /act request time, including loopback transport"
    result["qualification_limit_s"]=60
    (directory/"receipt.json").write_text(json.dumps(result,indent=2,default=str)+"\n")
    print(json.dumps(dict(case=name,success=instrument["successful"],score=result["row"]["score"],
                          act_s=result["policy_seconds"],stop=instrument["stop"],
                          lift_mm=instrument["lift_mm"],same_start=result["control_same_initial_physics"])),flush=True)


def main():
    p=argparse.ArgumentParser()
    for n in ("worker","pack","export","controls","output"):p.add_argument(n,type=Path)
    args=p.parse_args()
    if os.environ.get("RC_SAFETY_STOP")!="enforce":raise ValueError("Enforcement required")
    # Reuse the team's working SDK server launcher verbatim. The prior scorecard explicitly
    # measured contacts past the threshold; these trials enforce the native termination.
    src=args.worker.read_text()
    measure='os.environ["RC_SAFETY_STOP"] = "measure"'
    if src.count(measure)!=1:raise ValueError("Referenced worker changed")
    args.output.mkdir(exist_ok=False,parents=True)
    worker=(args.output/"native_worker.py").resolve()
    src=src.replace(measure,'os.environ["RC_SAFETY_STOP"] = "enforce"')
    # The engine and candidate HTTP server communicate across processes. This accommodates
    # a Torch-enabled policy Python with a different ABI from the native MuJoCo renderer.
    launch="command = [sys.executable, str(Path(__file__).resolve()),"
    if src.count(launch)!=1:raise ValueError("Worker SDK server launch changed")
    src=src.replace(launch,'command = [os.environ.get("RC_PANEL_POLICY_PYTHON",sys.executable), str(Path(__file__).resolve()),')
    worker.write_text(src)
    jobs=[]
    for ordinal,name in enumerate(("washer","mixed","tray","fixture"),1):
        info=json.loads((args.controls/name/"summary.json").read_text())
        jobs.append((name,ordinal,info,args.export.resolve(),args.pack.resolve(),worker,args.output.resolve()))
    (args.output/"inputs.json").write_text(json.dumps(dict(worker_original=digest(args.worker),
        worker_with_enforce=digest(worker),runner=digest(args.pack/"runner/rc_runner/episode.py"),
        model_files={p.name:digest(p) for p in (args.export/"weights").iterdir() if p.is_file()},root_manifest=digest(args.export/"source/manifest.json"),
        protocol=dict(cumulative_act_s=60,steps=1200,safety="enforce",camera="three_view",no_retries=True)),indent=2)+"\n")
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,jobs))


if __name__=="__main__":
    main()
