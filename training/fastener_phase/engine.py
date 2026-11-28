"""Isolated current-pack MuJoCo process. Only schema-v3 observations cross into the policy."""

import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TabletopEnv


def run(mode, seed, destination, inputs, max_steps):
    case = f"{mode}-{seed}"
    frames = destination / case
    frames.mkdir()
    teacher = (
        json.loads((inputs / f"{seed}.json").read_text())
        if (inputs / f"{seed}.json").exists()
        else None
    )
    if mode == "classical":
        from combined.policy import CombinedPolicy

        os.environ["RC_WEIGHTS_DIR"] = "/calibration"
        baseline = CombinedPolicy()
        baseline.load()
    env = TabletopEnv("bolt_to_tray")
    env.configure_episode("three_view", max_steps, None)
    env.render = True
    try:
        raw = env.reset(seed, {"profile": "public"})
        part = env.task.goals[0].part
        xyz0 = env.part_pose(part)[0].copy()
        first_close, first_touch, held_lift, max_disp = None, None, 0.0, 0.0
        reset = env.state_hash()
        step, decision = 0, 0
        applied, verified, traces = [], [], []
        with gzip.open(frames / "observations.jsonl.gz", "wt") as captures:
            while step < max_steps:
                obs = dict(
                    schema.encode_obs(env.spec, step, raw, 90), episode_id="specialist"
                )
                if step == 0:
                    rgb = hashlib.sha256(
                        b"".join(
                            base64.b64decode(obs[g][r])
                            for g in ("images", "goal")
                            for r in ("wrist", "left", "right")
                        )
                    ).hexdigest()
                # Small review frames retain the actual rendered view from each decision.
                (frames / f"{step:04}.jpg").write_bytes(
                    base64.b64decode(obs["images"]["right"])
                )
                if mode == "teacher":
                    captures.write(json.dumps(obs) + "\n")
                    command = teacher["sent"][step : step + 6]
                    if not command:
                        break
                    wire = {
                        "type": "action_chunk",
                        "actions": [
                            {"type": "joint_delta", "values": v[:6], "gripper": v[6]}
                            for v in command
                        ],
                    }
                elif mode == "hold":
                    wire = {
                        "type": "action_chunk",
                        "actions": [
                            {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
                        ]
                        * 6,
                    }
                elif mode == "classical":
                    wire = baseline.act(obs)
                else:
                    print(json.dumps(obs), flush=True)
                    wire = json.loads(input())
                actions = schema.parse_action(wire)
                for j, action in enumerate(actions):
                    if action.gripper < 0.5 and first_close is None:
                        first_close = step
                    target = env.target.copy()
                    env.render = j == len(actions) - 1
                    result = env.step(action)
                    raw = result.obs
                    delta = (env.target - target).tolist()
                    applied.append([*delta, float(action.gripper)])
                    xyz = env.part_pose(part)[0].copy()
                    touching = part in env._contact_parts()
                    if touching:
                        held_lift = max(held_lift, float(xyz[2] - xyz0[2]))
                        if first_touch is None:
                            first_touch = step
                    max_disp = max(max_disp, float(np.linalg.norm(xyz - xyz0)))
                    if teacher and step < len(teacher["hashes"]):
                        verified.append(env.state_hash() == teacher["hashes"][step])
                    traces.append(
                        dict(
                            step=step,
                            sent=[*action.values, action.gripper],
                            applied=applied[-1],
                            target=env.target.tolist(),
                            joint=raw.joint_pos.tolist(),
                            opening=raw.gripper,
                            part_xyz=xyz.tolist(),
                            robot_contact=touching,
                            score=result.score,
                        )
                    )
                    step += 1
                    if result.done:
                        break
                decision += 1
                if result.done or (mode == "teacher" and step >= len(teacher["sent"])):
                    break
        with gzip.open(frames / "trace.json.gz", "wt") as stream:
            json.dump(traces, stream)
        record = dict(
            seed=seed,
            variant=mode,
            steps=step,
            decisions=decision,
            success=result.success,
            score=result.score,
            doneness=result.doneness,
            stop=env.protective_stop,
            reset=reset,
            reset_rgb=rgb,
            first_close=first_close,
            first_robot_contact=first_touch,
            max_contact_lift_m=held_lift,
            max_object_displacement_m=max_disp,
            archive_physics_hashes_matched=sum(verified),
            archive_physics_hashes_compared=len(verified),
            released=env.last_eval.goals[0].released,
        )
        (frames / "result.json").write_text(json.dumps(record, indent=2))
        print(json.dumps({"result": record}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("seed", type=int)
    p.add_argument("destination", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("steps", type=int)
    a = p.parse_args()
    run(a.mode, a.seed, a.destination, a.inputs, a.steps)
