"""One isolated safety-enabled terminal rollout on one preregistered reset."""
import hashlib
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
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

HERE = Path(__file__).resolve().parent
RUN = Path(os.environ["ROUTE_RUN"])


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tree(root):
    root = Path(root)
    return digest({p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts})


def partial_reset(env, part):
    goal = next(g for g in env.task.goals if g.part == part)
    env._set_part(env.data, part, *env.seated_pose(goal))
    mujoco.mj_forward(env.model, env.data)
    for _ in range(40):
        mujoco.mj_step(env.model, env.data)
    env._refresh_scene_kinematics()
    env._start_xy = {p.name: env.part_pose(p.name)[0][:2].copy() for p in env.task.parts}
    slots = env._tray_slots()
    env._start_dist = [env._goal_distance(g, *slots.get(g.part, (0, 1))) for g in env.task.goals]
    assert [g.goal.part for g in env.evaluate().goals if g.met] == [part]
    return env._obs()


def simulate(env, policy, case):
    env.configure_episode("three_view", 1200, None)
    env.render = True
    raw = env.reset(case["seed"], options={"profile": "public", "room": case["room"]})
    assert env.enforce_safety_stop and env._room_switch.shown == case["room"]
    if case.get("seated"):
        raw = partial_reset(env, case["seated"])
    names = [p.name for p in env.task.parts] + list(env.active_clutter)
    start = {p: env.part_pose(p)[0].copy() for p in names}
    motion = dict.fromkeys(names, 0.)
    reset = dict(physics=env.state_hash())
    initial = [g.goal.part for g in env.evaluate().goals if g.met]
    goals = {g.part: g.seat for g in env.task.goals}
    touches, pads, reached = {}, {}, {}
    lost, violations = set(), set()
    stream = hashlib.sha256()
    first = None
    total_s = 0.
    last_grip = 1.
    calls = 0
    while True:
        wire = schema.encode_obs(env.spec, env.step_count, raw, 90)
        obs = {k: wire[k] for k in ("step", "instruction", "images", "goal", "proprio")}
        obs["episode_id"] = "development"
        t = perf_counter()
        resp = policy.act(obs)
        total_s += perf_counter() - t
        if not calls:
            first_dispatch = policy.diagnostics()
            reset.update({k: digest(obs[k]) for k in ("images", "goal", "proprio")})
        calls += 1
        actions = schema.parse_action(resp)
        for i, action in enumerate(actions):
            env.render = i == len(actions)-1
            prev = env.target.copy()
            res = env.step(action)
            delta = env.target - prev
            tick = env.step_count
            stream.update(np.asarray([*delta, action.gripper], dtype="<f8").tobytes())
            if first is None and (max(abs(delta)) > 1e-6 or abs(action.gripper - last_grip) > .02):
                first = dict(step=tick, delta=delta.tolist(), gripper=action.gripper)
            last_grip = action.gripper
            for n in env._contact_parts():
                touches.setdefault(n, tick)
            for c in env.data.contact[:env.data.ncon]:
                for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if b in env._geom_part and "pad" in (env.model.geom(a).name or "").lower():
                        pads.setdefault(env._geom_part[b], tick)
            for n in names:
                motion[n] = max(motion[n], float(np.linalg.norm(env.part_pose(n)[0]-start[n])))
            ev = env.last_eval
            violations.update(ev.violations)
            for g in ev.goals:
                if g.met and g.released and g.at_rest and g.goal.part not in initial:
                    reached.setdefault(g.goal.part, tick)
                if g.goal.part in initial and not g.pose_ok:
                    lost.add(g.goal.part)
            if res.done:
                break
        if res.done:
            break
        raw = res.obs
    final = [dict(part=g.goal.part, met=g.met, released=g.released, at_rest=g.at_rest,
                  pose_ok=g.pose_ok, wrong_seat=g.wrong_seat) for g in ev.goals]
    return dict(key=case["key"], instruction=obs["instruction"], reset=reset, initial=initial,
                goals=goals, first_dispatch=first_dispatch, last_dispatch=policy.diagnostics(),
                first_applied=first, robot_contact=touches, pad_contact=pads, new_at_rest=reached,
                final=final, order_ok=ev.order_ok, lost=sorted(lost), violations=sorted(violations),
                motion_mm={k:round(v*1000, 3) for k,v in motion.items()},
                decoy_disturbed=[n for n in names if n not in goals and motion[n]>.01],
                steps=tick, calls=calls, act_s=total_s, stop=env.protective_stop, score=res.score,
                success=res.success, applied_sha256=stream.hexdigest(), terminal=env.state_hash())


def run(arm, idx):
    src = RUN / arm
    sys.path.insert(0, str(src))
    entry = json.loads((src / "manifest.json").read_text())["entry_point"]
    mod, cls = entry.split(":")
    cv2.setNumThreads(1)
    sha = tree(src)
    if arm == "raw":
        assert sha == "89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6"
    wt = tree(os.environ["RC_WEIGHTS_DIR"])
    assert wt == "85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77"
    pack = (Path(os.environ["RC_ENGINE_DIR"]).parent / "PUBLISHED_FROM").read_text().strip()
    assert pack == "60b22acaa2deda6b93b18d8af04e178f62a7c561"
    policy = getattr(importlib.import_module(mod), cls)()
    begin = perf_counter()
    policy.load()
    loaded = perf_counter()
    case = json.loads((HERE / "manifest.json").read_text())[idx]
    task = TableTask.from_pack(case["spec"]) if "spec" in case else case["task"]
    env = TabletopEnv(task)
    try:
        row = simulate(env, policy, case)
    finally:
        env.close()
    row.update(arm=arm, source=sha, weights=wt, pack=pack, mujoco=mujoco.__version__,
               opencv=cv2.__version__, load_s=loaded-begin, elapsed_s=perf_counter()-begin)
    with (RUN / f"{arm}-{idx}.json").open("x") as f:
        json.dump(row, f, allow_nan=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
