"""Pair four public development resets with the frozen 80/20 executor protocol."""

import argparse
import base64
import hashlib
import json
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from evaluation.scale_public_fit import runner
from scale_public.protocol import stock

DEV = (25161000, 25161001, 25161016, 25161017)


def trial(arm, case, eng, cls, mod, predict, expected, dest):
    env = mod.make_env(eng, case)
    try:
        executor = cls()
        executor.load()
        env.render = True
        raw = mod.reset(env, case)
        initial = env.state_hash()
        if initial != expected["initial_hash"]:
            raise ValueError("reset state differs")
        applied_hash = hashlib.sha256()
        durations = []
        changed = clipped = 0
        while True:
            packet = eng.schema.encode_obs(env.spec, env.step_count, raw, 90)
            packet.pop("task_id", None)
            packet["episode_id"] = "episode"
            if not durations:
                cameras = {
                    g: {
                        k: hashlib.sha256(base64.b64decode(v)).hexdigest()
                        for k, v in packet[g].items()
                    }
                    for g in ("images", "goal")
                }
                if cameras != expected["reset_camera_sha256"]:
                    raise ValueError("reset cameras differ")
            tick = time.monotonic()
            pred = predict(packet)
            base = np.array(
                [
                    [*a.values, a.gripper]
                    for a in eng.schema.parse_action(executor.act(packet))
                ]
            )
            sent = runner.commands(base, pred, arm, packet["proprio"]["gripper"])
            if (
                not np.isfinite(sent).all()
                or np.abs(sent[:, :6]).max() > 0.050001
                or sent[:, 6].min() < 0
                or sent[:, 6].max() > 1
            ):
                raise ValueError("invalid emitted action")
            rows = eng.schema.parse_action(
                {
                    "type": "action_chunk",
                    "actions": [runner.wire_action(r) for r in sent],
                }
            )
            durations.append(time.monotonic() - tick)
            for j, cmd in enumerate(rows):
                before = env.target.copy()
                env.render = j == len(rows) - 1
                result = env.step(cmd)
                applied = np.r_[env.target - before, cmd.gripper]
                applied_hash.update(np.asarray(applied, dtype="<f8").tobytes())
                changed += int(np.max(np.abs(base[j] - sent[j])) > 1e-7)
                clipped += int(np.max(np.abs(applied - sent[j])) > 1e-6)
                raw = result.obs
                if result.done:
                    break
            if result.done:
                break
        row = {
            "arm": arm,
            "seed": case["seed"],
            "room": case["room"],
            "initial_hash": initial,
            "reset_camera_sha256": cameras,
            "score": float(result.score),
            "success": bool(result.success),
            "protective_stop": env.protective_stop,
            "steps": env.step_count,
            "terminal_hash": env.state_hash(),
            "applied_sha256": applied_hash.hexdigest(),
            "calls": len(durations),
            "cumulative_act_s": sum(durations),
            "p95_act_s": float(np.percentile(durations, 95)),
            "max_act_s": max(durations),
            "changed_rows": changed,
            "clipped_rows": clipped,
        }
        if arm != "smolvla" and (
            row["applied_sha256"] != expected["applied_sha256"]
            or row["score"] != expected["score"]
        ):
            raise ValueError("control reproduction differs")
        with (dest / f"{case['seed']}-{arm}.json").open("x") as f:
            json.dump(row, f, indent=2)
        print(
            arm,
            case["seed"],
            row["score"],
            row["calls"],
            row["cumulative_act_s"],
            flush=True,
        )
    finally:
        env.close()


def run(args):
    import os

    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("safety protocol differs")
    mod = stock()
    mod.verify_inputs()
    eng, cls = mod.runtime()
    cases = runner.cases("development")
    if tuple(r["seed"] for r in cases) != DEV:
        raise ValueError("unknown development panel")
    args.dest.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:

        def remote(packet):
            server.stdin.write(json.dumps(packet, separators=(",", ":")) + "\n")
            server.stdin.flush()
            value = np.asarray(json.loads(server.stdout.readline()))
            if value.shape != (6, 7) or not np.isfinite(value).all():
                raise ValueError("invalid student output")
            return value

        if "smolvla" in args.arms:
            start = time.monotonic()
            server = stack.enter_context(
                subprocess.Popen(
                    [
                        str(args.python),
                        "-u",
                        str(Path(__file__).with_name("server.py")),
                        str(args.assets),
                        str(args.export),
                        args.device,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            stack.callback(server.terminate)
            if json.loads(server.stdout.readline()) != {"ready": True}:
                raise RuntimeError("model load failed")
            print("model ready seconds", time.monotonic() - start, flush=True)
        for arm in args.arms:
            for case in cases:
                control = "shadow" if arm == "smolvla" else arm
                expected = json.loads(
                    (
                        args.data / "development-100" / f"{case['seed']}-{control}.json"
                    ).read_bytes()
                )
                # The 100-parent release predates camera hashes. The later freeze
                # records the same deterministic resets with identical reference state.
                camera_ref = json.loads(
                    (
                        args.data / "development-300" / f"{case['seed']}-shadow.json"
                    ).read_bytes()
                )
                if camera_ref["initial_hash"] != expected["initial_hash"]:
                    raise ValueError("camera audit refers to a different reset")
                expected["reset_camera_sha256"] = camera_ref["reset_camera_sha256"]
                mode = "flux" if arm in ("zero", "shadow") else arm
                predict = (
                    remote
                    if arm == "smolvla"
                    else runner.Student(args.data / "fit-100" / (mode + ".npz")).predict
                )
                trial(arm, case, eng, cls, mod, predict, expected, args.dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "dest"):
        p.add_argument(k, type=Path)
    for k in ("python", "assets", "export"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument(
        "--arms",
        nargs="+",
        choices=("flux", "rgb", "state", "shadow", "zero", "smolvla"),
        required=True,
    )
    run(p.parse_args())
