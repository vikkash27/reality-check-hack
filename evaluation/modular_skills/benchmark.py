"""Full-physics rollout of a frozen export on public or evaluator-owned task packs.

Run different exports in separate processes to prevent Python module-cache mixing.
The evaluator strips task IDs and all privileged metadata before participant calls.
"""
import argparse
import base64
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

from data_pipeline.sim import engine
from .export import hashes, verify_weights

ROLES = ("wrist", "left", "right")
WIRE_FIELDS = ("schema_version", "step", "instruction", "images", "goal", "proprio")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def packet_for_policy(wire):
    return dict({key: wire[key] for key in WIRE_FIELDS}, episode_id="evaluation-episode")


def reset_image_hashes(packet):
    per_view = {f"{field}.{role}": hashlib.sha256(base64.b64decode(packet[field][role], validate=True)).hexdigest()
                for field in ("images", "goal") for role in ROLES}
    return {"per_view_jpeg_sha256": per_view, "six_view_sha256": digest(per_view)}


def goal_summary(env):
    ev = env.evaluate()
    return {"goals": [{"part": g.goal.part, "met": bool(g.met), "pose_ok": bool(g.pose_ok),
                       "released": bool(g.released), "at_rest": bool(g.at_rest),
                       "wrong_seat": g.wrong_seat, "distance_m": float(g.distance),
                       "quality": float(g.quality)} for g in ev.goals], "violations": ev.violations}


def run_episode(eng, env, policy, seed, room, profile, cap, annotations=None):
    import numpy as np

    env.configure_episode("three_view", cap, None)
    env.render = True
    options = {"profile": profile}
    if room:
        options["room"] = room
    observation = env.reset(seed, options=options)
    initial = env.state_hash()
    wire = eng.schema.encode_obs(env.spec, 0, observation, 90)
    reset = reset_image_hashes(packet_for_policy(wire))
    requested, applied, physics = (hashlib.sha256() for _ in range(3))
    calls, seconds, max_call = 0, 0., 0.
    phases, score_events, first_met = [], [], {}
    previous_score = None
    clamped_steps, schema_clamped_steps = 0, 0
    while True:
        step = env.step_count
        packet = packet_for_policy(eng.schema.encode_obs(env.spec, step, observation, 90))
        start = time.perf_counter()
        response = policy.act(packet)
        duration = time.perf_counter() - start
        seconds += duration
        max_call = max(max_call, duration)
        calls += 1
        requested.update(bytes.fromhex(digest(response)))
        diag = policy.diagnostics() if hasattr(policy, "diagnostics") else {}
        stage = diag.get("stage", "unreported")
        if not phases or phases[-1]["stage"] != stage:
            if phases:
                phases[-1]["end_step"] = step
            phases.append({"stage": stage, "start_step": step, "end_step": step})
        actions = eng.schema.parse_action(response)
        raw_rows = response["actions"] if response.get("type") == "action_chunk" else [response]
        for index, action in enumerate(actions):
            raw_action = raw_rows[index]
            if (any(float(v) != float(w) for v, w in zip(raw_action["values"], action.values))
                    or float(raw_action["gripper"]) != float(action.gripper)):
                schema_clamped_steps += 1
            env.render = index == len(actions) - 1
            before = env.target.copy()
            result = env.step(action)
            command = np.asarray([*(env.target - before), action.gripper], dtype="<f8")
            applied.update(command.tobytes())
            state = env.state_hash()
            physics.update(bytes.fromhex(state))
            if result.limits.get("speed_scaled", {}).get("joint_clamp", False):
                clamped_steps += 1
            summary = goal_summary(env)
            compact = {"met": [g["part"] for g in summary["goals"] if g["met"]],
                       "pose_ok": [g["pose_ok"] for g in summary["goals"]],
                       "wrong_seat": [g["wrong_seat"] for g in summary["goals"]],
                       "violations": summary["violations"]}
            if compact != previous_score:
                score_events.append(dict(step=env.step_count, **compact))
                previous_score = compact
            for part in compact["met"]:
                first_met.setdefault(part, env.step_count)
            if annotations:
                annotations.write(json.dumps({"step": env.step_count, "phase": stage,
                    "physics_state_sha256": state, "commanded_delta_and_gripper": command.tolist(),
                    "goals": summary, "limits": result.limits,
                    "part_poses": {name: [np.asarray(v).tolist() for v in env.part_pose(name)]
                                   for name in env.part_body}}, sort_keys=True) + "\n")
            if result.done:
                break
        phases[-1]["end_step"] = env.step_count
        if result.done:
            break
        observation = result.obs
    for phase in phases:
        phase["steps"] = phase["end_step"] - phase["start_step"]
    return {"seed": seed, "room": room, "profile": profile, "instruction": packet["instruction"],
            "initial_state_sha256": initial, "reset": reset, "steps": env.step_count,
            "requested_action_sha256": requested.hexdigest(), "applied_action_sha256": applied.hexdigest(),
            "physics_chain_sha256": physics.hexdigest(), "final_state_sha256": env.state_hash(),
            "success": bool(result.success), "score": float(result.score), "quality": float(result.quality),
            "first_met_at_physics_step": first_met, "phases": phases, "scorer_events": score_events,
            "final": goal_summary(env), "final_diagnostics": diag, "policy_calls": calls,
            "in_process_act_s": round(seconds, 6), "max_in_process_act_s": round(max_call, 6),
            "joint_step_clamped_steps": clamped_steps,
            "schema_clamped_steps": schema_clamped_steps,
            "protective_stop": env.protective_stop, "safety_peaks": env.safety_peaks,
            "terminal_limits": result.limits}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--policy", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--engine", type=Path)
    cli.add_argument("--task-pack", type=Path, action="append", default=[], help="Evaluator-only pack directory")
    cli.add_argument("--task", action="append", dest="tasks", required=True)
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--room")
    cli.add_argument("--profile", default="public")
    cli.add_argument("--cap", type=int, default=1200)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--annotations-dir", type=Path, help="Optional per-physics-step ground truth outside participant")
    args = cli.parse_args()
    source, weights, output = args.policy.resolve(), args.weights.resolve(), args.out.resolve()
    if output.exists():
        cli.error("Choose a fresh output path")
    private_paths = [output, *[p.resolve() for p in args.task_pack]]
    if args.annotations_dir:
        private_paths.append(args.annotations_dir.resolve())
        if args.annotations_dir.exists():
            cli.error("Choose a fresh annotations directory")
    if any(p == source or source in p.parents for p in private_paths):
        cli.error("Evaluation outputs and task packs must remain outside the participant export")
    if not 1 <= args.cap <= 1200:
        cli.error("cap must be 1..1200; promotion requires 1200")
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    import cv2
    cv2.setNumThreads(1)
    eng = engine.load(args.engine)
    from rc_engine.tasks import builtin_catalog
    from rc_engine.packs import load_packs
    catalog = builtin_catalog()
    for pack in args.task_pack:
        load_packs(pack, catalog)
    # Import participant only after recording the exact frozen assets. No task/seed annotations enter it.
    source_hashes = hashes(source)
    weight_hashes = verify_weights(weights)
    sys.path.insert(0, str(source))
    entry = json.loads((source / "manifest.json").read_text())["entry_point"]
    module, name = entry.split(":")
    policy_type = getattr(importlib.import_module(module), name)
    report = {"protocol": "modular-skills-full-physics-v1", "entry_point": entry,
              "participant_sha256": source_hashes, "weights_sha256": weight_hashes,
              "task_pack_sha256": {str(p): hashes(p) for p in args.task_pack},
              "runtime": engine.provenance(eng), "opencv": cv2.__version__,
              "safety_mode_environment": os.environ.get("RC_SAFETY_STOP", "engine-default"),
              "max_steps": args.cap, "episodes": [],
              "timing_scope": "In-process policy.act only; HTTP/startup/peak memory require separate deployment gate"}
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.annotations_dir:
        args.annotations_dir.mkdir(parents=True)
    for task_index, task in enumerate(args.tasks):
        env = catalog.make(task)
        try:
            for seed_index, seed in enumerate(args.seeds):
                policy = policy_type()
                start = time.perf_counter()
                policy.load()
                load_s = time.perf_counter() - start
                annotation = None
                if args.annotations_dir:
                    annotation = args.annotations_dir / f"task-{task_index}-seed-{seed_index}.jsonl"
                stream = annotation.open("x") if annotation else None
                try:
                    row = run_episode(eng, env, policy, seed, args.room, args.profile, args.cap, stream)
                finally:
                    if stream:
                        stream.close()
                row.update(task=task, load_s=round(load_s, 6))
                if annotation:
                    row["annotations_sha256"] = hashlib.sha256(annotation.read_bytes()).hexdigest()
                report["episodes"].append(row)
                report["summary"] = {"episodes": len(report["episodes"]),
                    "completions": sum(r["success"] for r in report["episodes"]),
                    "mean_score": sum(r["score"] for r in report["episodes"]) / len(report["episodes"]),
                    "protective_stops": sum(r["protective_stop"] is not None for r in report["episodes"])}
                temporary = output.with_suffix(output.suffix + ".tmp")
                temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                temporary.replace(output)
                print(task, seed, row["success"], row["score"], row["steps"], flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
