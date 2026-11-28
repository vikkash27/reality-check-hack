"""Development-only: record wire observations plus simulator truth while the teacher holds the M16.

Run with the practice engine interpreter (numpy, mujoco, pillow):

    ~/Downloads/reality-check-practice/engine/.venv/bin/python \
        evaluation/challengers/fixture/held_bolt_evidence/capture.py --seed 10000 --out /tmp/held_bolt_s10000

Truth (bolt tip, axis, palm pose) is written to frames.json for *scoring only*. The deployed
estimator in held_bolt.py reads nothing but the wire observation.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np

TEACHER_REPO = Path(os.environ.get("RC_TEACHER_REPO", "/private/tmp/rc-dex6-fixture-bolt"))
TASK = "bolt_and_nut_to_fixture"
KEEP = ("lift", "orient", "standoff", "insert", "settle")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=3)
    args = parser.parse_args()
    sys.path.insert(0, str(TEACHER_REPO))
    from data_pipeline.sim import engine
    from data_pipeline.sim.fixture_bolt_teacher import FixtureBoltTeacher
    from data_pipeline.sim.replay import wire_action

    eng = engine.load()
    from rc_engine import cell
    env = eng.TabletopEnv(TASK)
    manager = eng.EpisodeManager({TASK: env}, 90)
    reset = manager.reset({"task_id": TASK, "seed": args.seed, "camera_configuration": "three_view",
                           "max_steps": 1200, "options": {"profile": "public"}})
    teacher = FixtureBoltTeacher(env, eng.mujoco)
    args.out.mkdir(parents=True, exist_ok=False)
    for cam, data in reset["observation"]["goal"].items():
        (args.out / f"goal_{cam}.jpg").write_bytes(base64.b64decode(data))
    frames, payload, step, base = [], reset, 0, np.array([0., 0., cell.BASE_Z])
    while not payload["done"] and step < 1200:
        delta, grip, phase = teacher.act(step)
        payload = manager.step({"episode_id": reset["episode_id"], "step": step,
                                "action": wire_action(np.concatenate([delta, [grip]]))})
        step = payload["step"]
        teacher.observe(payload["simulator_state"]["target"])
        if phase in KEEP and step % args.every == 0:
            obs = payload["observation"]
            pts = env.bolt_points(teacher.part.name)
            palm, rot = teacher._palm_pose()
            for cam in ("wrist", "right", "left"):
                (args.out / f"{step:04d}_{cam}.jpg").write_bytes(base64.b64decode(obs["images"][cam]))
            frames.append({"step": step, "phase": phase, "proprio": obs["proprio"],
                           "truth": {"tip_base": (pts["tip"] - base).tolist(),
                                     "under_head_base": (pts["under_head"] - base).tolist(),
                                     "head_base": (pts["head"] - base).tolist(),
                                     "axis": pts["axis"].tolist(),
                                     "palm_base": (palm - base).tolist(), "palm_rotation": rot.tolist(),
                                     "tip_in_palm": (rot.T @ (pts["tip"] - palm)).tolist(),
                                     "under_head_in_palm": (rot.T @ (pts["under_head"] - palm)).tolist(),
                                     "axis_in_palm": (rot.T @ pts["axis"]).tolist()}})
        if phase == "release":
            break
    (args.out / "frames.json").write_text(json.dumps({"task": TASK, "seed": args.seed, "frames": frames,
                                                     "plan": teacher.plan_info}, indent=1))
    print(args.out, len(frames), "frames; last phase", phase)
    return 0


if __name__ == "__main__":
    sys.exit(main())
