"""Run a single matched case offline with direct, public-wire participant calls."""
from collections import Counter
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import mujoco
import numpy as np
from rc_engine import schema

from identity import digest, tree
from panel import environment, RESERVED, ROOMS

HERE = Path(__file__).resolve().parent


def simulate(env, policy, layout):
    seed = RESERVED[0] + 10 + layout
    room = ROOMS[layout]
    env.configure_episode("three_view", 1200, None)
    env.render = True
    raw = env.reset(seed, options={"profile": "public", "room": room})
    assert env._room_switch.shown == room
    names = [p.name for p in env.task.parts] + list(env.active_clutter)
    initial = {n: env.part_pose(n)[0].copy() for n in names}
    peak = dict.fromkeys(names, 0.)
    first_touch, contact_ticks, visits = {}, Counter(), []
    goals = [(g.part, g.seat) for g in env.task.goals]
    reset = {"physics": env.state_hash()}
    applied = sha256()
    violations = set()
    act_s = 0.
    while True:
        wire = schema.encode_obs(env.spec, env.step_count, raw, 90)
        packet = {k: wire[k] for k in ("step", "instruction", "proprio", "images", "goal")}
        packet["episode_id"] = "anonymous"
        if not env.step_count:
            reset.update({k: digest(packet[k]) for k in ("images", "proprio", "goal")})
        before = perf_counter()
        response = policy.act(packet)
        act_s += perf_counter() - before
        if act_s >= 60:
            raise RuntimeError("local cumulative act budget exceeded")
        diag = policy.diagnostics()
        if not env.step_count:
            planned = [{**p, "nearest": min(names, key=lambda n: np.linalg.norm(initial[n][:2]-p["source_xy"]))}
                       for p in diag.get("placements", [])]
        actions = schema.parse_action(response)
        for i, action in enumerate(actions):
            env.render = i == len(actions)-1
            previous = env.target.copy()
            result = env.step(action)
            applied.update(np.asarray([*(env.target-previous), action.gripper], dtype="<f8").tobytes())
            for name in env._contact_parts():
                first_touch.setdefault(name, env.step_count)
                contact_ticks[name] += 1
            for name in names:
                peak[name] = max(peak[name], float(np.linalg.norm(env.part_pose(name)[0]-initial[name])))
            ev = env.last_eval
            met = [g.goal.part for g in ev.goals if g.met]
            if not visits or visits[-1][1] != met:
                visits.append((env.step_count, met))
            violations.update(ev.violations)
            if result.done:
                break
        if result.done:
            break
        raw = result.obs
    return dict(seed=seed, room=room, instruction=packet["instruction"], goals=goals, reset=reset,
                initial_xy={n: p[:2].tolist() for n, p in initial.items()},
                success=result.success, score=result.score, steps=env.step_count, stop=env.protective_stop,
                final=[dict(part=g.goal.part, met=g.met, pose_ok=g.pose_ok, released=g.released,
                            at_rest=g.at_rest, wrong_seat=g.wrong_seat) for g in ev.goals],
                order_ok=ev.order_ok, hold=env.hold, met_timeline=visits, violations=sorted(violations),
                first_touch=first_touch, contact_ticks=contact_ticks,
                max_move_mm={n: round(1000*v, 3) for n, v in peak.items()},
                wrong_move_over_10mm=[n for n in names if n not in dict(goals) and peak[n] > .010],
                plan=planned, reason=diag.get("grounding_reason") or diag.get("reason"),
                applied_sha256=applied.hexdigest(), safety_peaks=env.safety_peaks, native_act_s=round(act_s, 4))


def run(arm, source, layout, variant):
    freeze = json.loads((HERE / "freeze.json").read_text())
    assert tree(source) == freeze["arms"][arm]
    assert tree(os.environ["RC_WEIGHTS_DIR"]) == freeze["weights"]
    assert os.environ["RC_SAFETY_STOP"] == "enforce"
    assert (Path(os.environ["RC_ENGINE_DIR"]).parent / "PUBLISHED_FROM").read_text().strip() == freeze["pack"]
    sys.path.insert(0, str(source))
    module, cls = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    policy = getattr(importlib.import_module(module), cls)()
    cv2.setNumThreads(1)
    start = perf_counter()
    policy.load()
    load = perf_counter() - start
    env = environment(layout, variant)
    try:
        row = simulate(env, policy, layout)
    finally:
        env.close()
    return dict(arm=arm, layout=layout, variant=variant, load_s=load, elapsed_s=perf_counter()-start,
                mujoco=mujoco.__version__, cv=cv2.__version__, **row)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])), allow_nan=False))
