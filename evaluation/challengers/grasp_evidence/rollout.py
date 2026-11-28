"""Current-pack native evaluation. Simulator-only labels are collected after policy.act."""
import argparse
import base64
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from rc_engine import schema
from rc_engine.tasks.tabletop import TabletopEnv

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


class WireLearner:
    def act(self, obs):
        print(json.dumps({"obs": obs}), flush=True)
        return json.loads(input())


def policy(mode, state_path):
    if mode == "classical88":
        from combined.policy import CombinedPolicy
        model = CombinedPolicy()
        model.load()
        return model
    if mode == "classical_kit":
        from transfer_dispatch.policy import TransferDispatchPolicy
        model = TransferDispatchPolicy()
        model.load()
        return model
    if mode.startswith("state"):
        from safetensors.torch import load_file
        from training.fastener_phase.policy import FastenerPolicy
        if hashlib.sha256(state_path.read_bytes()).hexdigest() != PROTOCOL["state_only_control_sha256"]:
            raise ValueError("State-only checkpoint mismatch")
        model = FastenerPolicy()
        model.trunk = None
        model.restore(load_file(str(state_path)))
    else:
        model = WireLearner()
    if mode.endswith("_guard"):
        from guard import AcquisitionGuard
        from parameters import load_parameters
        model = AcquisitionGuard(model, load_parameters())
    return model


def contacts(env, part):
    geoms = set()
    for c in env.data.contact[:env.data.ncon]:
        for obj, robot in [(c.geom1, c.geom2), (c.geom2, c.geom1)]:
            if env._geom_part.get(obj) == part and env._robot_geom[robot]:
                geoms.add(env.model.geom(robot).name or env.model.body(env.model.geom_bodyid[robot]).name)
    return sorted(geoms)


def probe(obs, model):
    from guard import AcquisitionGuard, close_aligned
    from kinematics import TABLE_Z, rx, rz
    from parameters import load_parameters

    results = {}
    for key, changes in [("unmatched_instruction", {"instruction": "Sort all the hardware."}),
                         ("unchanged_goal", {"goal": obs["images"]})]:
        guard = AcquisitionGuard(model, load_parameters())
        wire = guard.act(dict(obs, **changes))
        results[key] = {"reason": guard.reason, "open_hold": all(
            a["gripper"] == 1. and not any(a["values"]) for a in wire["actions"])}
    # Identical RGB identity, instruction, proposed close, and frozen source
    # estimate. This isolates geometry arithmetic, not an achievable robot pose.
    guard = AcquisitionGuard(model, load_parameters())
    guard.start(obs)
    if guard.xy is not None:
        rotation = rz(guard.heading) @ rx(np.pi)
        p = np.r_[guard.xy, TABLE_Z + guard.height]
        results["near_far_aligned"] = [close_aligned(p + shift, rotation, guard.xy, guard.height,
                                                     guard.heading, guard.kind)
                                       for shift in [np.zeros(3), [.10, 0, 0]]]
    return results


def run(mode, seed, out, state_path):
    pack = Path(os.environ["GRASP_PACK"])
    if (pack / "PUBLISHED_FROM").read_text().strip() != PROTOCOL["pack"]:
        raise ValueError("Unexpected pack")
    model = policy(mode, state_path)
    env = TabletopEnv(PROTOCOL["scenario"])
    limit = PROTOCOL["max_steps"]
    env.configure_episode("three_view", limit, None)
    out.mkdir(parents=True, exist_ok=True)
    target_contacts, decoy_contacts, sources = set(), set(), Counter()
    first_close = first_contact = first_lift = first_block = None
    max_lift = pad_lift = both_lift = 0.
    step, durations, stages = 0, [], []
    try:
        raw = env.reset(seed, {"profile": PROTOCOL["profile"]})
        part = env.task.goals[0].part
        z0 = env.part_pose(part)[0][2]
        reset = env.state_hash()
        trace = out / f"{mode}-{seed}.jsonl.gz"
        with gzip.open(trace, "wt") as journal:
            while step < limit:
                obs = dict(schema.encode_obs(env.spec, step, raw, 90), episode_id="paired-reset")
                obs.pop("task_id", None)
                if step == 0:
                    rgb = hashlib.sha256(b"".join(base64.b64decode(obs[group][name]) for group
                        in ("images", "goal") for name in ("wrist", "left", "right"))).hexdigest()
                    instruction = obs["instruction"]
                    probes = probe(obs, model) if mode.endswith("_guard") else None
                tick = time.monotonic()
                wire = model.act(obs)
                durations.append(time.monotonic() - tick)
                actions = schema.parse_action(wire)
                source = getattr(model, "source", mode)
                stage = getattr(model, "stage", mode)
                if not stages or stages[-1][1] != stage:
                    stages.append([step, stage])
                if source == "geometry" and getattr(model, "proposed_close", None) and first_block is None:
                    first_block = step
                for j, action in enumerate(actions):
                    prev = env.target.copy()
                    env.render = j == len(actions) - 1
                    opening_before = raw.gripper
                    result = env.step(action)
                    raw = result.obs
                    lift = float(env.part_pose(part)[0][2] - z0)
                    touched = contacts(env, part)
                    wrong = env._contact_parts() - {part}
                    target_contacts.update(touched)
                    decoy_contacts.update(wrong)
                    pads = {name for name in touched if "pad" in name}
                    if touched:
                        max_lift = max(max_lift, lift)
                        if pads:
                            pad_lift = max(pad_lift, lift)
                        if any("left" in n for n in pads) and any("right" in n for n in pads):
                            both_lift = max(both_lift, lift)
                        if first_contact is None:
                            first_contact = [step, touched, float(action.gripper), float(raw.gripper)]
                        if first_lift is None and lift >= .03:
                            first_lift = step
                    if first_close is None and action.gripper < .5:
                        first_close = [step, float(action.gripper), float(opening_before), touched]
                    journal.write(json.dumps(dict(step=step, source=source, stage=stage,
                        sent=[*action.values, action.gripper], applied=(env.target - prev).tolist(),
                        opening=float(raw.gripper), palm=raw.ee_pos.tolist(), contacts=touched,
                        decoy_contacts=sorted(wrong), lift_m=lift)) + "\n")
                    sources[source] += 1
                    step += 1
                    if result.done or step >= limit:
                        break
                if result.done:
                    break
        goal = env.last_eval.goals[0]
        row = dict(mode=mode, seed=seed, reset=reset, rgb=rgb, instruction=instruction, steps=step,
                   decisions=len(durations), success=bool(result.success), score=float(result.score),
                   released=bool(goal.released), settled=bool(goal.at_rest), seated=bool(goal.pose_ok),
                   stop=env.protective_stop, commanded_source_steps=dict(sources), first_close=first_close,
                   first_target_contact=first_contact, first_lift=first_lift, first_block=first_block,
                   max_contact_lift_mm=round(1000*max_lift, 2), max_pad_lift_mm=round(1000*pad_lift, 2),
                   max_bilateral_pad_lift_mm=round(1000*both_lift, 2), target_contact_geoms=sorted(target_contacts),
                   decoy_contacts=sorted(decoy_contacts), phases=stages, reason=getattr(model, "reason", None),
                   probes=probes, direct_act_s=round(sum(durations), 3),
                   direct_act_p95_ms=round(np.quantile(durations, .95)*1000, 2),
                   trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest())
        (out / f"{mode}-{seed}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(json.dumps({"result": row}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["classical88", "classical_kit", "state", "state_guard", "flux", "flux_guard"])
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--state", type=Path)
    args = p.parse_args()
    run(args.mode, args.seed, args.out, args.state)
