"""Paired stock-engine trials. Only participant packets cross the policy boundary."""

import argparse
import base64
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = json.loads((HERE / "panel.json").read_text())
LOADER = (
    Path(os.environ.get("SCALE_ROOT", ".")).parents[1]
    / "scale-fit-v1/src/data_pipeline"
    if "SCALE_ROOT" in os.environ
    else None
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def boot():
    sys.path.insert(0, str(LOADER))
    from scale_public.protocol import stock

    mod = stock()
    mod.verify_inputs()
    engine, champion = mod.runtime()
    return mod, engine, champion


def trial(job):
    case, arm, dest = job
    mod, engine, champion = boot()
    case = dict(case, task=PANEL["task"], dx_m=PANEL["dx_m"])
    start = time.monotonic()
    if arm == "champion":
        policy = champion()
        policy.load()
    elif arm.startswith("hybrid-"):
        from .hybrid import controller

        policy = controller(arm)
    elif arm == "recorded":
        from .replay import recorded_control

        policy = recorded_control(case)
    else:
        from .bridge import LocalParticipant

        policy = LocalParticipant()
    startup = time.monotonic() - start
    env = mod.make_env(engine, case)
    events = dict.fromkeys(
        (
            "approach",
            "close",
            "pad",
            "two_pad",
            "two_pad_lift_10mm",
            "two_pad_lift_55mm",
            "rest_placement",
            "handoff",
            "stop",
        )
    )
    fingerprint = hashlib.sha256()
    calls, rows, elapsed, max_error = [], [], [], 0.0
    try:
        env.render = True
        raw = mod.reset(env, case)
        initial = env.state_hash()
        name = env.task.goals[0].part
        layout = mod.layout(env)["parts"][name]
        initial_z = layout["xyz"][2]
        pads = {
            i
            for i in range(env.model.ngeom)
            if (env.model.geom(i).name or "").endswith(("left_pad1", "right_pad1"))
        }
        if len(pads) != 2:
            raise ValueError("Unexpected pad geometry")
        while True:
            step = int(env.step_count)
            packet = engine.schema.encode_obs(env.spec, step, raw, 90)
            packet.pop("task_id")
            packet["episode_id"] = "episode"
            if step == 0:
                cameras = {
                    g: {k: digest(base64.b64decode(v)) for k, v in packet[g].items()}
                    for g in ("images", "goal")
                }
                # Exercise the exact loaded participant; real reset uses a separate episode ID.
                start = time.monotonic()
                policy.act(dict(packet, episode_id="warmup"))
                warmup = time.monotonic() - start
            start = time.monotonic()
            is_hybrid = arm.startswith("hybrid-")
            if is_hybrid:
                policy.pickup.last_timing = None
            action = policy.act(packet)
            elapsed.append(time.monotonic() - start)
            commands = engine.schema.parse_action(action)
            phase = policy.diagnostics().get("stage", "unknown")
            if phase.startswith("transport") and events["handoff"] is None:
                events["handoff"] = step
            calls.append(
                {
                    "step": step,
                    "stage": phase,
                    "seconds": elapsed[-1],
                    "count": len(commands),
                }
            )
            if is_hybrid:
                calls[-1]["remote"] = policy.pickup.last_timing
            calls[-1].update(
                measured_gripper=packet["proprio"]["gripper"],
                palm_xyz=packet["proprio"]["ee_pos"],
                sent_gripper=[c.gripper for c in commands],
            )
            capture = os.environ.get("ACT_CAPTURE_DIR")
            if capture and case["seed"] == int(os.environ["ACT_CAPTURE_SEED"]):
                capture_dir = Path(capture) / f"{case['seed']}-{arm}"
                capture_dir.mkdir(parents=True, exist_ok=True)
                for role, wire_jpeg in packet["images"].items():
                    (capture_dir / f"{step}-{role}.jpg").write_bytes(
                        base64.b64decode(wire_jpeg)
                    )
                if step == 0:
                    for role, wire_jpeg in packet["goal"].items():
                        (capture_dir / f"goal-{role}.jpg").write_bytes(
                            base64.b64decode(wire_jpeg)
                        )
            for j, command in enumerate(commands):
                before = env.target.copy()
                env.render = j == len(commands) - 1
                result = env.step(command)
                raw = result.obs
                applied = np.r_[env.target - before, command.gripper].astype("<f8")
                fingerprint.update(applied.tobytes())
                contact = set()
                for c in env.data.contact[: env.data.ncon]:
                    if c.dist <= 0:
                        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                            if a in pads and env._geom_part.get(b) == name:
                                contact.add(a)
                lift = float(env.part_pose(name)[0][2] - initial_z)
                goal = env.last_eval.goals[0]
                predicates = {
                    "approach": command.gripper >= 0.5
                    and np.max(abs(applied[:6])) > 0.0001,
                    "close": command.gripper < 0.5,
                    "pad": bool(contact),
                    "two_pad": len(contact) == 2,
                    "two_pad_lift_10mm": len(contact) == 2 and lift >= 0.010,
                    "two_pad_lift_55mm": len(contact) == 2 and lift >= 0.055,
                    "rest_placement": goal.met and goal.at_rest and goal.released,
                    "stop": bool(env.protective_stop),
                }
                for event, occurs in predicates.items():
                    if occurs and events[event] is None:
                        events[event] = int(env.step_count)
                rows.append(
                    [
                        int(env.step_count),
                        applied.tolist(),
                        len(contact),
                        lift,
                        bool(goal.met),
                        bool(goal.at_rest),
                        bool(goal.released),
                        (
                            env.data.geom_xpos[sorted(pads)].mean(axis=0)
                            - env.part_pose(name)[0]
                        ).tolist(),
                    ]
                )
                if result.done:
                    break
            if arm != "champion" and not result.done:
                max_error = max(
                    max_error, float(np.max(abs(policy.target - env.target)))
                )
                if max_error > 1e-8:
                    raise RuntimeError(f"Controller target drift: {max_error} rad")
            if result.done:
                break
        report = {
            "case": case,
            "arm": arm,
            "posture": layout["posture"],
            "initial_hash": initial,
            "reset_camera_sha256": cameras,
            "applied_sha256": fingerprint.hexdigest(),
            "terminal_hash": env.state_hash(),
            "steps": int(env.step_count),
            "success": bool(result.success),
            "score": float(result.score),
            "stop": env.protective_stop,
            "events": events,
            "call_count": len(calls),
            "policy_seconds": sum(elapsed),
            "warmup_seconds": warmup,
            "startup_seconds": startup,
            "call_p95_ms": float(np.percentile(elapsed, 95) * 1000),
            "peak_safety": env.safety_peaks,
            "max_controller_target_error_rad": max_error if arm != "champion" else None,
        }
        if arm.startswith("hybrid-"):
            remote = [c["remote"] for c in calls if c["remote"] is not None]
            report["remote_round_trip_seconds"] = sum(r["round_trip_s"] for r in remote)
            report["gpu_inference_seconds"] = sum(r["gpu_inference_s"] for r in remote)
            report["gpu_requests"] = len(remote)
            report["bridge_retries"] = sum(r["retries"] for r in remote)
            report["estimated_policy_seconds_without_bridge"] = (
                sum(elapsed)
                - report["remote_round_trip_seconds"]
                + report["gpu_inference_seconds"]
            )
        dest.mkdir(parents=True, exist_ok=True)
        prefix = dest / f"{case['seed']}-{arm}"
        trace = gzip.compress(
            json.dumps(
                {"calls": calls, "rows": rows}, separators=(",", ":"), allow_nan=False
            ).encode(),
            mtime=0,
        )
        prefix.with_suffix(".json.gz").write_bytes(trace)
        report["trace_sha256"] = digest(trace)
        prefix.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            case["seed"],
            arm,
            report["posture"],
            report["steps"],
            report["score"],
            flush=True,
        )
    finally:
        env.close()
        if hasattr(policy, "close"):
            policy.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("champion", "recorded", "act"))
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--public-smoke",
        action="store_true",
        help="Run previously collected non-panel controls",
    )
    args = parser.parse_args()
    cases = PANEL["cases"]
    if args.public_smoke:
        from .replay import public_cases

        cases = public_cases()
    elif args.arm == "recorded":
        parser.error("Recorded prefix is restricted to public smoke fixtures")
    if args.dest.exists() and any(args.dest.glob(f"*-{args.arm}.*")):
        raise FileExistsError("Use a fresh output directory")
    if args.arm == "act":
        snapshot = Path(os.environ["ACT_SNAPSHOT"]).resolve()
        identity_file = snapshot.parent / "identity.json"
        identity = json.loads(identity_file.read_bytes())
        if Path(os.environ["ACT_SOURCE"]).resolve() != snapshot.parent / "source":
            raise ValueError("Use paired staged source and snapshot")
        for name, expected in identity["files"].items():
            if digest((snapshot.parent / name).read_bytes()) != expected:
                raise ValueError(f"Staged artifact changed: {name}")
        freeze = {
            "identity": identity,
            "panel_sha256": digest((HERE / "panel.json").read_bytes()),
            "cases": cases,
            "recorded_prefix_control": False,
            "runtime": {
                "engine_python": sys.version,
                "policy_python": os.environ["ACT_PYTHON"],
                "safety": os.environ["RC_SAFETY_STOP"],
            },
        }
        args.dest.mkdir(parents=True, exist_ok=True)
        with (args.dest / "act-freeze.json").open("x") as output:
            json.dump(freeze, output, indent=2)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(trial, [(c, args.arm, args.dest) for c in cases]))
