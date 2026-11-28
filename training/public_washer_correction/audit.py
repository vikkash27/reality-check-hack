"""Independent physical safety replay with per-substep seat observation and exact export loading."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from data_pipeline.sim import engine
from .controller import install
from .head import load_picker
from .panel import cases


def check(job):
    import sys
    import cv2

    cv2.setNumThreads(1)
    root, group, seed, room, task, mode = job
    reportdir = root / "audit" / mode
    reportdir.mkdir(exist_ok=True, parents=True)
    if mode == "rgb_only":
        source = root / "rgb-export/source"
        sys.path.insert(0, str(source))
        os.environ["RC_WEIGHTS_DIR"] = str(root / "rgb-export/weights")
        from washer_correction.rgb_policy import RGBReleasePolicy

        policy = RGBReleasePolicy()
    else:
        from transfer_dispatch.policy import TransferDispatchPolicy

        policy = TransferDispatchPolicy()
    policy.load()
    if mode == "flux":
        pick, _ = load_picker(root, mode)
        install(policy, pick)
    eng = engine.load()
    env = eng.TabletopEnv(task)
    action_hash = hashlib.sha256()
    wrong = {}
    violations = {}
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = True
        raw = env.reset(seed, options={"profile": "public", "room": room})
        initial = env.state_hash()
        while True:
            wire = dict(
                eng.schema.encode_obs(env.spec, env.step_count, raw, 90),
                episode_id=f"physical-{task}-{seed}",
            )
            rows = eng.schema.parse_action(policy.act(wire))
            for i, row in enumerate(rows):
                prev = env.target.copy()
                env.render = i + 1 == len(rows)
                outcome = env.step(row)
                action_hash.update(
                    np.r_[env.target - prev, row.gripper].astype("<f8").tobytes()
                )
                for g in env.last_eval.goals:
                    if g.wrong_seat:
                        wrong.setdefault(
                            g.goal.part + ":" + g.wrong_seat, env.step_count
                        )
                for violation in env.last_eval.violations:
                    violations.setdefault(violation, env.step_count)
                if outcome.done:
                    break
            if outcome.done:
                break
            raw = outcome.obs
        physical = root / mode / str(seed) / "result.json"
        if not physical.exists() and mode == "rgb_only" and group != "washer_test":
            physical = root / "scripted" / str(seed) / "result.json"
        first = json.loads(physical.read_text())
        matched = (
            first["executed_actions"] == action_hash.hexdigest()
            and first["initial"] == initial
            and outcome.score == first["score"]
            and outcome.success == first["success"]
        )
        record = dict(
            mode=mode,
            seed=seed,
            group=group,
            matched=matched,
            applied_sha256=action_hash.hexdigest(),
            source=str(type(policy).__module__) + ":" + type(policy).__name__,
            steps=env.step_count,
            success=bool(outcome.success),
            score=float(outcome.score),
            stop=env.protective_stop,
            first_wrong_seat_step=wrong,
            first_violation_step=violations,
        )
        (reportdir / f"{seed}.json").write_text(json.dumps(record, indent=2))
        if not matched:
            raise ValueError(f"physical replay differs {mode} {seed}")
    finally:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("mode", choices=("flux", "scripted", "rgb_only"))
    cli.add_argument("--workers", type=int, default=2)
    a = cli.parse_args()
    batch = [(a.root, *c, a.mode) for c in cases() if c[0].endswith("_test")]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(check, batch))
