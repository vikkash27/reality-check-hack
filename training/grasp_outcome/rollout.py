"""Native paired MuJoCo runs. Only participant packets reach the executor."""

import argparse
import base64
import gzip
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.sim import engine

from .common import BRANCHES, PROTOCOL, acquired, cases, digest, encoded


def policy_for(arm, weights):
    from transfer_dispatch.policy import TransferDispatchPolicy
    from verified_reacquire import VerifiedPolicy

    if arm == "student":
        from .student import build

        return build(json.loads(weights.read_text()))
    policy = (TransferDispatchPolicy if arm == "executor" else VerifiedPolicy)()
    policy.load()
    return policy


def trial(eng, folder, split, arm, seed, room, condition, model):
    start = time.perf_counter()
    policy = policy_for(arm, model)
    load_s = time.perf_counter() - start
    env = eng.TabletopEnv(PROTOCOL["task"])
    try:
        return episode(
            eng, env, policy, folder, split, arm, seed, room, condition, load_s
        )
    finally:
        env.close()


def episode(eng, env, policy, folder, split, arm, seed, room, condition, load_s):
    start = time.perf_counter()
    env.render = True
    env.configure_episode("three_view", PROTOCOL["max_steps"], None)
    raw = env.reset(seed, options={"profile": "public", "room": room})
    initial_hash = env.state_hash()
    target = env.task.goals[0].part
    names = [p.name for p in env.task.parts] + list(env.active_clutter)
    initial = {n: env.part_pose(n)[0].copy() for n in names}
    moved = dict.fromkeys(names, 0.0)
    touched = set()
    stage = "detect"
    pre = first_lift = None
    attempts = retries = 0
    records, packets, journal, stages = [], [], [], []
    act_s = 0.0
    ok, jpg = cv2.imencode(".jpg", np.full((360, 640, 3), 82, np.uint8))
    assert ok
    blank = base64.b64encode(jpg).decode()
    trace = hashlib.sha256()
    while True:
        t = env.step_count
        packet = eng.schema.encode_obs(env.spec, t, raw, 90)
        packet.update(episode_id="episode", task_id="tabletop")
        if condition.startswith("covered") and attempts == 1 and stage == "lift":
            packet["images"] = dict(packet["images"], right=blank)
        if t == 0:
            reset_packet = digest(encoded(packet))
        tick = time.perf_counter()
        wire = policy.act(packet)
        act_s += time.perf_counter() - tick
        previous, stage = stage, policy.diagnostics()["stage"]
        if previous != stage:
            stages.append([t, stage])
            if stage == "close":
                attempts += 1
                pre = packet
            if stage == "retry":
                retries += 1
            if stage == "lift" and attempts == 1:
                first_lift = t
            if previous == "lift" and stage in BRANCHES and pre is not None:
                touch = env._contact_parts()
                rise = float(env.part_pose(target)[0][2] - initial[target][2])
                pair = {"pre": pre, "post": packet}
                pair_id = digest(encoded(pair))
                records.append(
                    {
                        "attempt": attempts,
                        "pre_step": pre["step"],
                        "post_step": t,
                        "pair_sha256": pair_id,
                        "state_hash": env.state_hash(),
                        "prefix_sha256": trace.hexdigest(),
                        "target_touch": target in touch,
                        "touching": sorted(touch),
                        "rise_m": rise,
                        "acquired": acquired(touch, target, rise),
                        "decision": stage,
                    }
                )
                if split != "test" or attempts == 1:
                    packets.append((pair_id, pair))
                pre = None
        commands = eng.schema.parse_action(wire)
        for i, command in enumerate(commands):
            step = env.step_count
            inject = (
                condition.endswith("miss")
                and attempts == 1
                and (stage == "close" or (stage == "lift" and step < first_lift + 12))
            )
            delivered = replace(command, gripper=1.0) if inject else command
            before = env.target.copy()
            env.render = i == len(commands) - 1
            result = env.step(delivered)
            applied = [*(env.target - before), float(delivered.gripper)]
            sent = [*command.values, float(command.gripper)]
            trace.update(np.asarray(applied, dtype="<f8").tobytes())
            journal.append([step, sent, applied, inject])
            touched.update(env._contact_parts())
            for n in names:
                moved[n] = max(
                    moved[n], float(np.linalg.norm(env.part_pose(n)[0] - initial[n]))
                )
            if result.done:
                break
        if result.done:
            break
        raw = result.obs
    wrong = set(names) - {target}
    terminal = env.evaluate()
    row = {
        "split": split,
        "arm": arm,
        "seed": seed,
        "room": room,
        "condition": condition,
        "target": target,
        "reset_state": initial_hash,
        "reset_packet": reset_packet,
        "attempts": attempts,
        "retries": retries,
        "pairs": records,
        "stages": stages,
        "success": bool(result.success),
        "score": float(result.score),
        "protective_stop": env.protective_stop,
        "steps": env.step_count,
        "wrong_touched": sorted(wrong & touched),
        "wrong_moved": sorted(n for n in wrong if moved[n] > 0.01),
        "violations": terminal.violations,
        "terminal_distance_m": terminal.goals[0].distance,
        "issued_applied_sha256": digest(encoded(journal)),
        "end": "protective_stop"
        if env.protective_stop
        else "done"
        if result.success
        else "step_limit",
        "applied_sha256": trace.hexdigest(),
        "injected_ticks": sum(r[3] for r in journal),
        "direct_act_s": act_s,
        "load_s": load_s,
        "rollout_s": time.perf_counter() - start,
    }
    folder.mkdir(parents=True, exist_ok=True)
    for pair_id, pair in packets:
        path = folder / (pair_id + ".json.gz")
        if not path.exists():
            path.write_bytes(gzip.compress(encoded(pair), mtime=0))
    stem = f"{seed}-{condition}"
    if split != "test":
        (folder / (stem + ".commands.gz")).write_bytes(
            gzip.compress(encoded(journal), mtime=0)
        )
    temp = folder / (stem + ".tmp")
    temp.write_bytes(encoded(row))
    temp.rename(folder / (stem + ".json"))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=PROTOCOL["parents"])
    p.add_argument("arm", choices=["executor", "handcrafted", "student"])
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if args.split != "test" and args.arm != "handcrafted":
        p.error("Teacher collection requires the pinned handcrafted arm")
    if args.arm == "student" and not args.model:
        p.error("Student requires frozen weights")
    os.environ["RC_SAFETY_STOP"] = "measure"
    cv2.setNumThreads(1)
    eng = engine.load()
    folder = args.output / args.split / args.arm
    for i, (seed, room, condition) in enumerate(cases(args.split)):
        if i % args.shards != args.shard:
            continue
        if (folder / f"{seed}-{condition}.json").exists():
            raise FileExistsError(f"Refusing to overwrite {seed}-{condition}")
        row = trial(
            eng, folder, args.split, args.arm, seed, room, condition, args.model
        )
        print(seed, condition, row["end"], len(row["pairs"]), flush=True)


if __name__ == "__main__":
    main()
