"""Terminal, paired public physics tests. Runs on private immutable model files."""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from data_pipeline.sim.replay import wire_action
from training.scale_public_fit.model import Student, digest
from training.scale_public_fit.participant import commands

ARMS = ("shadow", "flux", "zero", "state", "rgb", "standalone")
ROLES = ("office", "workshop", "industrial_bay", "real_cell")
PROTOCOL_HASH = "d1f5196178e26733bc941e9934b7c77ad724a7b57985e65af33a182c6a6fdd73"


def cases(panel):
    if panel == "sealed":
        code = subprocess.check_output(
            ["git", "show", "90369bc:data_pipeline/public_curriculum/protocol.py"]
        )
        if hashlib.sha256(code).hexdigest() != PROTOCOL_HASH:
            raise ValueError("sealed protocol changed")
        namespace = {"__file__": __file__}
        exec(compile(code, "<public curriculum protocol>", "exec"), namespace)
        return list(namespace["cases"]("sealed"))
    return [
        dict(
            seed=seed,
            task="bolt_to_tray" if i < 2 else "bolt_and_nut_to_fixture",
            room=ROLES[i],
            dx_m=0,
        )
        for i, seed in enumerate((25161000, 25161001, 25161016, 25161017))
    ]


def trial(args):
    case, arm, weights, dest, loader = args
    sys.path.insert(0, str(loader))
    from scale_public.protocol import stock

    mod = stock()
    mod.verify_inputs()
    eng, cls = mod.runtime()
    student = Student(
        weights
        / (("flux" if arm in ("zero", "shadow", "standalone") else arm) + ".npz")
    )
    start = time.monotonic()
    env = mod.make_env(eng, case)
    try:
        executor = cls()
        executor.load()
        env.render = True
        raw = mod.reset(env, case)
        initial = env.state_hash()
        setup_s = time.monotonic() - start
        calls = changes = clipped = 0
        inference_s = max_delta = max_applied = sum_change = 0.0
        first_change = first_applied = goal_ablation = None
        applied_hash = hashlib.sha256()
        while True:
            packet = eng.schema.encode_obs(env.spec, env.step_count, raw, 90)
            packet.pop("task_id", None)
            packet["episode_id"] = "episode"
            if not calls:
                reset_cameras = {
                    group: {
                        k: hashlib.sha256(base64.b64decode(v)).hexdigest()
                        for k, v in packet[group].items()
                    }
                    for group in ("images", "goal")
                }
            tick = time.monotonic()
            pred = student.predict(packet)
            if not calls and arm == "flux":
                # Counterfactual only. The action passed to physics retains the actual goal.
                original_goal = student.goal
                student.goal = None
                no_displacement = student.predict(dict(packet, goal=packet["images"]))
                student.goal = original_goal
                goal_ablation = np.abs(pred - no_displacement).max(axis=0).tolist()
            if arm == "standalone":
                base = np.zeros_like(pred)
            else:
                acts = eng.schema.parse_action(executor.act(packet))
                base = np.array([[*a.values, a.gripper] for a in acts])
            sent = commands(base, pred, arm, packet["proprio"]["gripper"])
            if (
                not np.isfinite(sent).all()
                or np.abs(sent[:, :6]).max() > 0.050001
                or sent[:, 6].min() < 0
                or sent[:, 6].max() > 1
            ):
                raise ValueError("unsafe policy output")
            rows = eng.schema.parse_action(
                {"type": "action_chunk", "actions": [wire_action(r) for r in sent]}
            )
            inference_s += time.monotonic() - tick
            calls += 1
            for j, cmd in enumerate(rows):
                before = env.target.copy()
                env.render = j == len(rows) - 1
                result = env.step(cmd)
                applied = np.r_[env.target - before, cmd.gripper]
                if first_applied is None:
                    first_applied = applied.tolist()
                applied_hash.update(np.asarray(applied, dtype="<f8").tobytes())
                diff = float(abs(sent[j] - base[j]).max())
                if diff > 1e-7:
                    changes += 1
                    if first_change is None:
                        first_change = env.step_count - 1
                sum_change += diff
                clipped += int(np.max(np.abs(applied - sent[j])) > 1e-6)
                max_delta = max(max_delta, float(abs(sent[j, :6]).max()))
                max_applied = max(max_applied, float(abs(applied[:6]).max()))
                raw = result.obs
                if result.done:
                    break
            if result.done:
                break
        subtype = (
            "fixture"
            if case["task"] != "bolt_to_tray"
            else "washer"
            if "washer" in packet["instruction"]
            else "bolt"
        )
        row = dict(
            seed=case["seed"],
            task=case["task"],
            room=case["room"],
            subtype=subtype,
            arm=arm,
            initial_hash=initial,
            reset_camera_sha256=reset_cameras,
            applied_sha256=applied_hash.hexdigest(),
            first_applied=first_applied,
            goal_to_current_max_delta=goal_ablation,
            terminal_hash=env.state_hash(),
            success=bool(result.success),
            score=float(result.score),
            protective_stop=env.protective_stop,
            steps=env.step_count,
            calls=calls,
            startup_s=setup_s,
            cumulative_act_s=inference_s,
            wall_s=time.monotonic() - start,
            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_rss_unit="bytes" if platform.system() == "Darwin" else "KiB",
            changed_sent_rows=changes,
            first_changed_row=first_change,
            mean_command_change=sum_change / env.step_count,
            max_joint_command=max_delta,
            max_applied_increment=max_applied,
            clipped_rows=clipped,
            goals_released=[bool(g.released) for g in env.last_eval.goals],
            decoys_clear=bool(env.last_eval.decoys_clear),
        )
        file = dest / f"{case['seed']}-{arm}.json"
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, sort_keys=True))
        tmp.replace(file)
        print(case["seed"], arm, row["success"], round(row["score"], 3), flush=True)
    finally:
        env.close()


def run(panel, weights, dest, loader, workers):
    selected = cases(panel)
    fit = json.loads((weights / "fit.json").read_bytes())
    if panel == "sealed" and len(fit["parents"]) != 1000:
        raise ValueError("sealed requires final freeze")
    if {r["seed"] for r in selected}.intersection(fit["parents"]):
        raise ValueError("overlapping train and benchmark parents")
    hashes = {k: digest(weights / (k + ".npz")) for k in ("flux", "state", "rgb")}
    if any(fit["modes"][k]["weights_sha256"] != v for k, v in hashes.items()):
        raise ValueError("weight file changed since fit")
    dest.mkdir(exist_ok=True, parents=True)
    identity = dict(
        models=hashes,
        panel=selected,
        arms=list(ARMS),
        evaluator=digest(Path(__file__)),
        mixer=digest(
            Path(__file__).parents[2] / "training/scale_public_fit/participant.py"
        ),
        policy=digest(Path(__file__).parents[2] / "training/scale_public_fit/model.py"),
        pack="60b22acaa2deda6b93b18d8af04e178f62a7c561",
        executor="7dc723c6ce81fac35d72a179f6be42bc5663d0c3",
        os=platform.platform(),
        hardware=platform.machine(),
        safety=os.environ.get("RC_SAFETY_STOP"),
        fit=digest(weights / "fit.json"),
    )
    freeze = dest / "freeze.json"
    if freeze.is_file():
        if identity != json.loads(freeze.read_bytes()):
            raise ValueError("frozen candidate or evaluation protocol changed")
    else:
        with freeze.open("x") as f:
            json.dump(identity, f, indent=2)
    jobs = [
        (r, arm, weights, dest, loader)
        for r in selected
        for arm in ARMS
        if not (dest / f"{r['seed']}-{arm}.json").exists()
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(trial, jobs))
    rows = [
        json.loads((dest / f"{r['seed']}-{arm}.json").read_bytes())
        for r in selected
        for arm in ARMS
    ]
    if any(
        len({x["initial_hash"] for x in rows if x["seed"] == r["seed"]}) != 1
        for r in selected
    ):
        raise ValueError("same-seed controls had unequal initial state")
    if any(
        len(
            {
                json.dumps(x.get("reset_camera_sha256"), sort_keys=True)
                for x in rows
                if x["seed"] == r["seed"]
            }
        )
        != 1
        for r in selected
    ):
        raise ValueError("paired reset cameras differ")
    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for family in ("all", "bolt", "washer", "fixture"):
            group = [
                x for x in rows if x["arm"] == arm and family in ("all", x["subtype"])
            ]
            summary[arm][family] = dict(
                n=len(group),
                complete=sum(x["success"] for x in group),
                mean_score=float(np.mean([x["score"] for x in group])),
                stops=sum(bool(x["protective_stop"]) for x in group),
                max_act_s=max(x["cumulative_act_s"] for x in group),
                changed_rows=sum(x["changed_sent_rows"] for x in group),
            )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("development", "sealed"))
    for k in ("weights", "dest", "loader"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.panel, a.weights, a.dest, a.loader, a.workers)
