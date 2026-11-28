"""Current-pack MuJoCo worker. The learned path receives only participant observations."""

import hashlib
import json
import sys
import time

import cv2
from rc_engine import schema
from rc_engine.tasks.tabletop import TabletopEnv
from transfer_dispatch.policy import TransferDispatchPolicy

from training.grey_kit_adapter.controller import Handoff


def run(task, seed, room, arm):
    cv2.setNumThreads(1)
    calls = []

    def predict(obs):
        print(json.dumps({"observation": obs}), flush=True)
        values = json.loads(input())
        calls.append({"step": obs["step"], "heading": values})
        return values

    classical = TransferDispatchPolicy()
    classical.load()
    policy = Handoff(classical, None if arm == "classical" else predict)
    env = TabletopEnv(task)
    try:
        env.render = True
        env.configure_episode("three_view", 1200, None)
        raw = env.reset(seed, options={"profile": "public", "room": room})
        reset = env.state_hash()
        close = touch = None
        latency = []
        while True:
            step = env.step_count
            wire = schema.encode_obs(env.spec, step, raw, 90)
            obs = {
                k: wire[k]
                for k in (
                    "instruction",
                    "images",
                    "goal",
                    "proprio",
                    "schema_version",
                    "step",
                )
            }
            obs["episode_id"] = "grey-kit-eval"
            if step == 0:
                digest = hashlib.sha256(
                    json.dumps(obs, sort_keys=True).encode()
                ).hexdigest()
            tick = time.monotonic()
            actions = schema.parse_action(policy.act(obs))
            latency.append(time.monotonic() - tick)
            for i, action in enumerate(actions):
                if close is None and action.gripper < 0.5:
                    close = env.step_count
                env.render = i == len(actions) - 1
                result = env.step(action)
                raw = result.obs
                if touch is None and env._contact_parts():
                    touch = env.step_count
                if result.done:
                    break
            if result.done:
                break
        record = {
            "task": task,
            "seed": seed,
            "room": room,
            "arm": arm,
            "reset": reset,
            "observation_sha256": digest,
            "success": bool(result.success),
            "score": float(result.score),
            "steps": env.step_count,
            "stop": env.protective_stop,
            "first_close": close,
            "first_contact": touch,
            "predictions": calls,
            "policy_s": sum(latency),
            "calls": len(latency),
            "force_enforcement": env.enforce_safety_stop,
            "max_force_n": float(env.safety_peaks["tcp_force_n"]),
            "goals_met": [bool(g.met) for g in env.last_eval.goals],
            "decoys_clear": bool(env.last_eval.decoys_clear),
        }
        print(json.dumps({"result": record}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
