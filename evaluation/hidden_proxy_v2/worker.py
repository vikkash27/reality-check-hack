"""One diagnostic episode per clean interpreter. Private case files never leave the evaluator."""

import base64
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from identity import digest, tree
from rc_engine import schema
from rc_engine.tasks.tabletop import Goal, TableTask, TabletopEnv

HERE = Path(__file__).resolve().parent


def camera_hashes(wire):
    return {
        kind: {
            role: hashlib.sha256(
                base64.b64decode(views[role], validate=True)
            ).hexdigest()
            for role in ("left", "right", "wrist")
        }
        for kind, views in ((name, wire[name]) for name in ("images", "goal"))
    }


def partial_start(env):
    goal = env.task.goals[0]
    env._set_part(env.data, goal.part, *env.seated_pose(goal))
    mujoco.mj_forward(env.model, env.data)
    for _ in range(40):
        mujoco.mj_step(env.model, env.data)
    env._refresh_scene_kinematics()
    env._start_xy = {
        p.name: env.part_pose(p.name)[0][:2].copy() for p in env.task.parts
    }
    slots = env._tray_slots()
    env._start_dist = [
        env._goal_distance(g, *slots.get(g.part, (0, 1))) for g in env.task.goals
    ]
    assert [g.met for g in env.evaluate().goals] == [True, False]
    return env._obs()


def semantics(env):
    """Evaluate synthetic states after the participant exits; never step a participant on these."""
    env._home()
    env._seat_goals(env.data)
    env.data.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    env._first_met = list(range(1, len(env.task.goals) + 1))
    # Move decoys to neutral table positions so a terminal collision cannot taint this check.
    for i, decoy in enumerate(env.task.decoys):
        env._set_part(
            env.data,
            decoy.part,
            np.array([0.58, -0.36 + 0.15 * i, 0.04]),
            np.array([1.0, 0, 0, 0]),
        )
    mujoco.mj_forward(env.model, env.data)
    result = {"positive": bool(env.evaluate().success_now)}
    if env.task.ordered:
        env._first_met.reverse()
        result["reversed_order_rejected"] = not env.evaluate().success_now
        env._first_met.reverse()
    target = env.task.goals[-1]
    other = (
        "tray"
        if target.seat != "tray"
        else "bore_"
        + env.task.part(target.part).part.part_id.split("_")[1].split("x")[0]
    )
    env._set_part(env.data, target.part, *env.seated_pose(Goal(target.part, other)))
    mujoco.mj_forward(env.model, env.data)
    result["wrong_destination_rejected"] = not env.evaluate().goals[-1].met
    env._seat_goals(env.data)
    decoy = env.task.decoys[-1].part
    env._set_part(env.data, decoy, *env.seated_pose(Goal(decoy, "tray")))
    mujoco.mj_forward(env.model, env.data)
    result["decoy_rule_fires"] = not env.evaluate().decoys_clear
    return result


def execute(env, policy, parent, case):
    env.configure_episode("three_view", 1200, None)
    env.render = True
    raw = env.reset(
        parent["seed"], options={"profile": "public", "room": parent["room"]}
    )
    assert env._room_switch.shown == parent["room"] and env.enforce_safety_stop
    partial = parent["family"] == "partial"
    if partial:
        raw = partial_start(env)
    initial = {p.name: env.part_pose(p.name)[0].copy() for p in env.task.parts}
    initial_met = [g.goal.part for g in env.evaluate().goals if g.met]
    reset = {"physics": env.state_hash()}
    moves = dict.fromkeys(initial, 0.0)
    decoys = [d.part for d in env.task.decoys]
    first_touch = {}
    violations = set()
    wrong_seats = set()
    applied, responses = hashlib.sha256(), hashlib.sha256()
    partial_lost = moved = False
    calls = 0
    elapsed = 0.0
    illustrations = {}
    capture = parent["index"] == 0
    while True:
        wire = schema.encode_obs(env.spec, env.step_count, raw, 90)
        packet = {
            k: wire[k] for k in ("step", "instruction", "proprio", "images", "goal")
        }
        packet["episode_id"] = case["episode_id"]
        if not calls:
            assert packet["instruction"] == case["spec"]["instructions"][0]
            reset.update(proprio=digest(packet["proprio"]), **camera_hashes(wire))
            if capture:
                illustrations.update(
                    start=wire["images"]["left"], goal=wire["goal"]["left"]
                )
        start = time.perf_counter()
        response = policy.act(packet)
        elapsed += time.perf_counter() - start
        calls += 1
        responses.update(bytes.fromhex(digest(response)))
        actions = schema.parse_action(response)
        for i, action in enumerate(actions):
            env.render = i == len(actions) - 1
            before = env.target.copy()
            result = env.step(action)
            command = np.asarray(
                [*(env.target - before), action.gripper], dtype="<f8"
            ).tobytes()
            applied.update(command)
            moved |= any(action.values)
            for n in env._contact_parts():
                first_touch.setdefault(n, env.step_count)
            for n, pos in initial.items():
                moves[n] = max(
                    moves[n], float(np.linalg.norm(env.part_pose(n)[0] - pos))
                )
            ev = env.last_eval
            if partial and not ev.goals[0].pose_ok:
                partial_lost = True
            violations.update(ev.violations)
            wrong_seats.update(
                (g.goal.part, g.wrong_seat) for g in ev.goals if g.wrong_seat
            )
            if result.done:
                break
        if result.done:
            break
        raw = result.obs
    if capture:
        env.render = True
        terminal = schema.encode_obs(env.spec, env.step_count, env._obs(), 90)
        illustrations["terminal"] = terminal["images"]["left"]
    disturbed = [n for n in decoys if moves[n] > 0.010]
    final = [
        {
            "part": g.goal.part,
            "seat": g.goal.seat,
            "met": g.met,
            "pose_ok": g.pose_ok,
            "released": g.released,
            "at_rest": g.at_rest,
            "wrong_seat": g.wrong_seat,
        }
        for g in ev.goals
    ]
    strict = (
        result.success
        and ev.success_now
        and not violations
        and not disturbed
        and not partial_lost
    )
    for name, jpg in illustrations.items():
        img = cv2.imdecode(
            np.frombuffer(base64.b64decode(jpg), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
        assert ok
        illustrations[name] = base64.b64encode(encoded).decode()
    return {
        "reset": reset,
        "parent": digest(parent),
        "case": digest(case),
        "family": parent["family"],
        "room": parent["room"],
        "instruction": packet["instruction"],
        "initial_met": initial_met,
        "final": final,
        "order_ok": ev.order_ok,
        "violations": sorted(violations),
        "wrong_seats": sorted(wrong_seats),
        "partial_lost": partial_lost,
        "decoys": decoys,
        "disturbed": disturbed,
        "max_motion_mm": {k: round(v * 1000, 3) for k, v in moves.items()},
        "touch": first_touch,
        "hold_only": not moved,
        "steps": env.step_count,
        "protective_stop": env.protective_stop,
        "strict": bool(strict),
        "success": result.success,
        "score": result.score,
        "calls": calls,
        "act_s": elapsed,
        "responses_sha256": responses.hexdigest(),
        "applied_sha256": applied.hexdigest(),
        "terminal_command_sha256": hashlib.sha256(command).hexdigest(),
        "terminal_state": env.state_hash(),
        "safety_peaks": env.safety_peaks,
        "illustrations": illustrations,
    }


def main(arm, parent_index, variant):
    pin = json.loads((HERE / "pins.json").read_text())
    bank_path = HERE / "A.json"
    commitments = json.loads((HERE / "commitments.json").read_text())
    assert (
        hashlib.sha256(bank_path.read_bytes()).hexdigest()
        == commitments["A"]["manifest_sha256"]
    )
    bank = json.loads(bank_path.read_text())
    assert bank["split"] == "A"
    parent = bank["parents"][parent_index]
    case = parent["cases"][variant]
    source = Path("/arms") / arm
    assert (
        tree(source) == pin["arms"][arm]
        and tree(os.environ["RC_WEIGHTS_DIR"]) == pin["weights"]
    )
    assert Path("/pack/PUBLISHED_FROM").read_text().strip() == pin["pack"]
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())[
        "entry_point"
    ].split(":")
    cv2.setNumThreads(1)
    start = time.perf_counter()
    policy = getattr(importlib.import_module(module), name)()
    policy.load()
    load_s = time.perf_counter() - start
    env = TabletopEnv(TableTask.from_pack(case["spec"]))
    try:
        row = execute(env, policy, parent, case)
        row["semantic_checks"] = semantics(env)
        return dict(
            arm=arm,
            p=parent_index,
            v=variant,
            load_s=load_s,
            mujoco=mujoco.__version__,
            opencv=cv2.__version__,
            **row,
        )
    finally:
        env.close()


if __name__ == "__main__":
    print(
        json.dumps(
            main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])), allow_nan=False
        )
    )
