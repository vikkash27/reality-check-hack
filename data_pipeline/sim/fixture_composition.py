"""Development-only physical two-placement demonstrations on the stock fixture scorer."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from . import engine
from .nut_teacher import NutToPocketTeacher
from .replay import replay_fast, wire_action
from .seeds import check_seed
from .teacher import UnsupportedScene


TASK = "bolt_and_nut_to_fixture"


class TeacherEnvironment:
    """Choose one part/goal for a single-part teacher; the live world's full task stays intact."""
    def __init__(self, world, shape):
        self.world = world
        part, = [p for p in world.task.parts if p.part.shape == shape and any(g.part == p.name for g in world.task.goals)]
        goal, = [g for g in world.task.goals if g.part == part.name]
        self.task = replace(world.task, parts=(part,), goals=(goal,))

    def __getattr__(self, name):
        return getattr(self.world, name)


def load_bolt(path):
    spec = importlib.util.spec_from_file_location("data_pipeline.sim.fixture_bolt_teacher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FixtureBoltTeacher


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run(eng, bolt_class, seed, order, output, verify):
    check_seed(seed)
    env = eng.TabletopEnv(TASK)
    actions, hashes, phases, hold_steps = [], [], [], []
    speed = Counter()
    handoff = None
    first_met = {}
    unsupported = None
    final = None
    try:
        env.render = False
        env.configure_episode("three_view", 1200, None)
        env.reset(seed, {"profile": "public"})
        teachers = {"bolt": bolt_class, "nut": NutToPocketTeacher}
        envs = {part: TeacherEnvironment(env, part) for part in order}
        part = order[0]
        teacher = None
        for step in range(1200):
            if teacher is None:
                try:
                    teacher = teachers[part](envs[part], eng.mujoco)
                except UnsupportedScene as exc:
                    unsupported = str(exc)
                    break
                if not np.array_equal(teacher.q_target, env.target):
                    raise ValueError("commanded joint target lost at handoff")
            delta, grip, phase = teacher.act(step)
            label = part + "." + phase
            if not phases or phases[-1]["name"] != label:
                target = teacher.phase
                phases.append(dict(name=label, step=step, palm_xyz=env.data.site_xpos[env.tip].tolist(),
                                   commanded_rad=env.target.tolist(), gripper=grip,
                                   waypoint_xyz=None if target.pos is None else target.pos.tolist(),
                                   waypoint_rotation=None if target.rot is None else target.rot.tolist()))
            action = [*delta, grip]
            parsed, = eng.schema.parse_action(wire_action(action))
            final = env.step(parsed)
            teacher.observe(env.target)
            actions.append(action)
            hashes.append(env.state_hash())
            speed.update(final.limits["speed_scaled"])
            for state in env.last_eval.goals:
                if state.met:
                    first_met.setdefault(state.goal.part, env.step_count)
            if env.last_eval.success_now:
                hold_steps.append(env.step_count)
            else:
                hold_steps.clear()
            if final.done:
                break
            if phase == "hold" and part == order[0]:
                handoff = dict(step=env.step_count, goals={s.goal.part:s.met for s in env.last_eval.goals},
                               command=env.target.tolist())
                part = order[1]
                teacher = None
            elif phase == "hold" and teacher.state.phase_step >= 25:
                break
        row = dict(seed=seed, room=env.episode.room, order=order, steps=env.step_count,
                   score=None if final is None else final.score, success=bool(final and final.success),
                   quality=None if final is None else final.quality, hold_steps=hold_steps, first_met=first_met,
                   end="unsupported" if unsupported else ("success" if final.success else "stopped"),
                   unsupported=unsupported, last_phase=phases[-1]["name"] if phases else None,
                   final_goals=None if final is None else asdict(env.last_eval), handoff=handoff,
                   engine_limits=dict(speed))
        if row["success"] and (len(hold_steps)<eng.HOLD_STEPS or not env.last_eval.decoys_clear):
            raise ValueError("Inconsistent official success evidence")
    finally:
        env.close()
    if row["success"]:
        if verify:
            row["replay"] = replay_fast(eng, TASK, seed, "public", 1200, np.array(actions), hashes)
            if not (row["replay"]["success"] and row["replay"]["steps"] == len(actions) and row["replay"]["hashes_match"]):
                raise ValueError("Fresh-engine replay did not reproduce this trajectory")
        name = f"{seed}-{'-'.join(order)}"
        trajectory = json.dumps({"task":TASK,"seed":seed,"order":order,"requested":actions,"state_hashes":hashes},
                                separators=(",",":"),allow_nan=False).encode()
        (output / f"{name}.json").write_bytes(trajectory)
        row["trajectory_sha256"] = hashlib.sha256(trajectory).hexdigest()
        dump(output / f"{name}-phases.json", phases)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--orders", default=["bolt-nut","nut-bolt"], nargs="+", choices=("bolt-nut","nut-bolt"))
    parser.add_argument("--bolt-teacher",type=Path,default=Path(__file__).with_name("fixture_bolt_teacher.py"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    eng=engine.load()
    bolt=load_bolt(args.bolt_teacher)
    report=dict(runtime=engine.provenance(eng),task=TASK,goal_hold_required=eng.HOLD_STEPS,
                bolt_teacher_sha256=hashlib.sha256(args.bolt_teacher.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                nut_sha256=hashlib.sha256(Path(__file__).with_name("nut_teacher.py").read_bytes()).hexdigest(),episodes=[])
    for seed in args.seeds:
        for order in args.orders:
            row=run(eng,bolt,seed,order.split("-"),args.out,args.verify)
            report["episodes"].append(row)
            dump(args.out/"results.json",report)
            print(seed,order,row["score"],row["steps"],row["first_met"],row["unsupported"],flush=True)


if __name__ == "__main__":
    main()
