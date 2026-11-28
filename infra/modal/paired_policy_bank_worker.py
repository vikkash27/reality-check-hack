"""Run two locked participants on the exact same native engine and eight seeded scenes."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from worker import ENGINE_PATH, SCRATCH, request, service, wait_ready

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
SEEDS = (0, 1, 2, 3)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def trial(policy, name, task, seed):
    payload = request(8090, "reset", {"task_id":task, "seed":seed, "options":{"profile":"public"},
                                     "camera_configuration":"three_view", "max_steps":1200})
    initial = payload["observation"]
    fields = ("goal", "images", "instruction", "proprio", "task_id", "step")
    identity = fingerprint({f:initial[f] for f in fields})
    physics = fingerprint(payload["simulator_state"])
    actions, hashes = hashlib.sha256(), hashlib.sha256()
    timings = []
    applied_total = 0
    while not payload["done"]:
        before = payload["step"]
        obs = dict(payload["observation"], episode_id=payload["episode_id"])
        started = time.monotonic()
        action = policy.act(obs)
        timings.append(time.monotonic() - started)
        payload = request(8090, "step", {"step":before, "episode_id":obs["episode_id"], "action":action})
        info = payload["info"]
        applied = info["applied"]
        if len(info["substep_hashes"]) != applied or payload["step"] != before + applied or not 1 <= applied <= 16:
            raise ValueError("Engine step count or journal broke alignment")
        actions.update(encoded([before, applied, action]))
        for state_hash in info["substep_hashes"]:
            hashes.update(bytes.fromhex(state_hash))
        applied_total += applied
    if applied_total != payload["step"]:
        raise ValueError("Engine did not apply the recorded action sequence")
    return {"policy":name, "task":task, "seed":seed, "instruction":initial["instruction"],
            "initial_observation_sha256":identity, "initial_physics_sha256":physics,
            "actions_sha256":actions.hexdigest(), "applied_state_hashes_sha256":hashes.hexdigest(),
            "final_state_hash":payload["info"]["state_hash"], "score":payload["score"], "quality":payload["quality"],
            "success":payload["success"], "steps":applied_total, "policy_calls":len(timings),
            "act_seconds":round(sum(timings),6), "max_act_seconds":round(max(timings),6),
            "reason":(policy.diagnostics().get("reason") if name=="hybrid" else None)}


def main():
    import torch
    from policy.entrypoint import TeamPolicy
    from hybrid.policy import HybridPolicy

    SCRATCH.mkdir(exist_ok=True)
    (SCRATCH / "nvidia-egl.json").write_text(json.dumps({"file_format_version":"1.0.0",
                                  "ICD":{"library_path":"libEGL_nvidia.so.0"}}))
    with ExitStack() as stack:
        proc = service(stack, "bank-engine", [sys.executable, "-m", "rc_engine", "--tasks", ",".join(TASKS)],
                       {**os.environ, "PYTHONPATH":ENGINE_PATH})
        ready, engine_start = wait_ready(8090, proc)
        models = {}
        loads = {}
        os.environ.pop("RC_HYBRID_PLAN_REPLAY", None)
        for name, cls, weights in (("flux_v1", TeamPolicy, "/fitted-weights"),
                                   ("hybrid", HybridPolicy, "/hybrid-weights")):
            os.environ["RC_WEIGHTS_DIR"] = weights
            start = time.monotonic()
            models[name] = cls()
            models[name].load()
            loads[name] = round(time.monotonic()-start,3)
        warm = request(8090,"reset",{"task_id":TASKS[0],"seed":0,"max_steps":1200,"options":{"profile":"public"}})
        warm_times = {}
        for name, policy in models.items():
            started = time.monotonic()
            policy.act(dict(warm["observation"],episode_id="warmup"))
            warm_times[name] = round(time.monotonic()-started,3)
        print("ENV " + json.dumps({"engine":ready, "engine_start_s":engine_start, "policy_load_s":loads,
                "warm_act_s":warm_times,"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__)}), flush=True)
        for seed in SEEDS:
            for task in TASKS:
                pair = []
                for name, policy in models.items():
                    row = trial(policy,name,task,seed)
                    pair.append(row)
                    print("EPISODE " + json.dumps(row),flush=True)
                for field in ("initial_observation_sha256", "initial_physics_sha256"):
                    if pair[0][field] != pair[1][field]:
                        raise ValueError(f"Pair reset mismatch on {task} {seed}: {field}")


if __name__ == "__main__":
    main()
