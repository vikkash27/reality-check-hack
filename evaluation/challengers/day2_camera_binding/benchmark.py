"""Run one exported participant on matched public-pack layouts and save runner journals."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import mujoco
import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv

from .panel import NEAR, scenarios

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
WEIGHTS = "85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77"
ENGINE = "ca154939daf7f9841adffde639f1cafae994fe7a9436fc07d19b83db13d8202b"
FIELDS = ("schema_version", "step", "instruction", "proprio", "images", "goal")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tree(root):
    return digest({
        file.relative_to(root).as_posix(): sha256(file.read_bytes()).hexdigest()
        for file in sorted(root.rglob("*")) if file.is_file()
        and not {".git", "__pycache__"}.intersection(file.relative_to(root).parts)
    })


def environment(task):
    env = TabletopEnv(task if isinstance(task, str) else TableTask.from_pack(task))
    env.configure_episode("three_view", 1200, None)
    return env


def observe(env, raw):
    wire = schema.encode_obs(env.spec, env.step_count, raw, 90)
    return {**{k: wire[k] for k in FIELDS if k in wire}, "episode_id": "anonymous"}


def reset(env, seed, room):
    env.render = True
    packet = observe(env, env.reset(seed, options={"profile": "public", "room": room}))
    if env._room_switch.shown != room:
        raise ValueError(f"Unavailable room {room!r}")
    return packet


def reset_key(env, packet):
    return {"physics": env.state_hash(), **{k: digest(packet[k]) for k in ("images", "proprio")}}


def simulate(policy, row, journal, *, audit=None):
    seed, room, case, task, instruction, alternative = row
    env = environment(task)

    def write(kind, **values):
        if journal is not None:
            journal.write(json.dumps({"type": kind, **values}, allow_nan=False) + "\n")

    try:
        packet = reset(env, seed, room)
        key = reset_key(env, packet)
        if audit is not None:
            audit.attach(env)
        goal = packet["goal"]
        if alternative:
            alternate = environment(alternative)
            try:
                swapped = reset(alternate, seed, room)
                if reset_key(alternate, swapped) != key:
                    raise ValueError("Goal intervention changed the physical reset")
                goal = swapped["goal"]
            finally:
                alternate.close()
        text = instruction or packet["instruction"]
        goals = {g.part: g.seat for g in env.task.goals}
        initial = {part: env.part_pose(part)[0].copy() for part in env.part_body}
        truth_distances = {}
        if isinstance(task, dict):
            tray = np.asarray(env.seats["tray"].xy)
            truth_distances = {n: float(np.linalg.norm(initial[n][:2] - tray)) for n in ("a", "b")}
            relative = min if packet["instruction"] == NEAR else max
            if relative(truth_distances, key=truth_distances.get) not in goals:
                raise ValueError(f"Invalid authored relation for {seed} {case}: {truth_distances}")
        names = [p.name for p in env.task.parts] + list(env.active_clutter)
        peak, lift = dict.fromkeys(names, 0.), dict.fromkeys(names, 0.)
        first_contact, stages, violations = {}, [], set()
        clamps = Counter()
        applied, latency = sha256(), []
        write("episode_start", task_id=case, seed=seed, instruction=text, camera_configuration="three_view")
        while True:
            step = env.step_count
            packet.update(instruction=text, goal=goal)
            if not step:
                write("reset", response={"observation": packet})
            elif journal is not None:
                write("policy_request_full", step=step, body=json.dumps({
                    k: packet[k] for k in ("images", "proprio")
                }))
            if audit is not None:
                phase_before = policy.diagnostics().get("stage") if step else "episode_start"
            start = perf_counter()
            response = policy.act(packet)
            latency.append((perf_counter() - start) * 1000)
            if sum(latency) >= 60000:
                raise RuntimeError("Local cumulative native policy-call budget exceeded")
            diag = policy.diagnostics()
            if audit is not None:
                audit.chunk(phase_before, diag.get("stage"))
            if not stages or stages[-1][1] != diag.get("stage"):
                stages.append([step, diag.get("stage")])
            if not step:
                binding = [dict(p, nearest=min(
                    names, key=lambda name: np.linalg.norm(initial[name][:2] - p["source_xy"])
                )) for p in diag.get("placements", [])]
                inventory = diag.get("inventory", [])
            actions = schema.parse_action(response)
            for index, action in enumerate(actions):
                env.render = index == len(actions) - 1
                previous = env.target.copy()
                result = env.step(action)
                if audit is not None:
                    audit.step(env, action, result)
                applied.update(np.asarray([*(env.target - previous), action.gripper], dtype="<f8").tobytes())
                clamps.update(result.limits["speed_scaled"])
                ev = env.last_eval
                violations.update(ev.violations)
                for name in env._contact_parts():
                    first_contact.setdefault(name, env.step_count)
                for name in names:
                    delta = env.part_pose(name)[0] - initial[name]
                    peak[name] = max(peak[name], float(np.linalg.norm(delta)))
                    lift[name] = max(lift[name], float(delta[2]))
                if result.done:
                    break
            write("step", step=step, action=response, applied=index + 1, act_ms={"total": latency[-1]})
            if result.done:
                break
            packet = observe(env, result.obs)
        final = [dict(part=g.goal.part, seat=g.goal.seat, met=g.met, pose_ok=g.pose_ok,
                      released=g.released, at_rest=g.at_rest, wrong_seat=g.wrong_seat) for g in ev.goals]
        report = dict(seed=seed, room=room, case=case, instruction=text, goals=goals, reset=key,
                      goal_sha256=digest(goal), source_distance_to_tray_m=truth_distances,
                      success=result.success, score=result.score,
                      steps=env.step_count, hold=env.hold, final=final, stops=env.protective_stop,
                      violations=sorted(violations), clamps=dict(clamps), first_contact=first_contact,
                      peak_move_mm={n: round(1000 * peak[n], 2) for n in names},
                      peak_lift_mm={n: round(1000 * lift[n], 2) for n in names},
                      decoy_moves=[n for n in names if n not in goals and peak[n] > .010],
                      reason=diag.get("grounding_reason") or diag.get("reason"),
                      binding=binding, inventory=inventory, stages=stages, applied_sha256=applied.hexdigest(),
                      native_calls=len(latency), native_act_s=round(sum(latency) / 1000, 4),
                      native_p95_ms=round(float(np.percentile(latency, 95)), 3))
        if audit is not None:
            report["robot_safety"] = audit.report()
        if journal is not None:
            env.render = True
            packet = observe(env, env._obs())
            write("final_observation", step=env.step_count, observation={
                k: packet[k] for k in ("images", "proprio")
            })
            write("episode_end", **report)
        return report
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", choices=("development", "fresh", "portability"), required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-seed", type=int, help="With --record, limit journals to one seed")
    args = parser.parse_args()
    engine = Path(os.environ["RC_ENGINE_DIR"]).resolve()
    weights = Path(os.environ["RC_WEIGHTS_DIR"]).resolve()
    if (engine.parent / "PUBLISHED_FROM").read_text().strip() != PACK:
        raise ValueError("Expected the frozen participant portal pack")
    if tree(engine) != ENGINE or tree(weights) != WEIGHTS:
        raise ValueError("Engine files or calibration differ from the frozen input")
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Set RC_SAFETY_STOP=enforce")
    cv2.setNumThreads(1)
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), name)
    args.output.mkdir(parents=True)
    report = dict(arm=source.name, arm_sha256=tree(source), bank=args.bank, engine=ENGINE,
                  pack=PACK, weights=WEIGHTS, runtime=platform.platform(),
                  python=platform.python_version(), opencv=cv2.__version__, mujoco=mujoco.__version__,
                  panel_sha256=sha256(Path(__file__).with_name("panel.py").read_bytes()).hexdigest(),
                  harness_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), cases=[])
    start = perf_counter()
    for row in scenarios(args.bank):
        seed, _, case, *_ = row
        if args.seed is not None and seed != args.seed:
            continue
        policy = constructor()
        before = perf_counter()
        policy.load()
        load_ms = (perf_counter() - before) * 1000
        recording = args.record and args.record_seed in (None, seed)
        if recording and case in {"near", "far", "wrong-seat", "bolt_to_tray", "bolt_and_nut_to_fixture"}:
            with (args.output / f"episode-{seed}-{case}.jsonl").open("x") as journal:
                result = simulate(policy, row, journal)
        else:
            result = simulate(policy, row, None)
        report["cases"].append(dict(result, load_ms=round(load_ms, 3)))
        report["wall_s"] = round(perf_counter() - start, 2)
        out = args.output / "report.json"
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(out)
        print(seed, case, result["success"], round(result["score"], 2), result["reason"], flush=True)
    if not report["cases"]:
        parser.error("No matching cases")


if __name__ == "__main__":
    main()
