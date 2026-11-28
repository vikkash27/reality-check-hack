"""Independently verify first applied GPU predictions and count ACT-authority rows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .hybrid import controller
from .run import PANEL, boot
from .traces import verified_trace


def audit(panel, out):
    mod, engine, _ = boot()
    results = []
    for case in PANEL["cases"]:
        path = panel / f"{case['seed']}-hybrid-normal.json"
        report = json.loads(path.read_bytes())
        trace = json.loads(verified_trace(path))
        recorded = np.asarray([r[1] for r in trace["rows"]], dtype="<f8")
        learned = []
        for c in trace["calls"]:
            if c["remote"] is not None:
                if c["stage"] != "act_pickup":
                    raise ValueError("GPU pickup advanced after deterministic handoff")
                learned.extend(recorded[c["step"] : c["step"] + c["count"]])
        trace_rows = np.asarray(learned, dtype="<f8")
        env = mod.make_env(engine, dict(case, task="bolt_to_tray", dx_m=0))
        p = controller("hybrid-normal")
        try:
            env.render = True
            raw = mod.reset(env, case)
            if env.state_hash() != report["initial_hash"]:
                raise ValueError("Reset changed")
            obs = engine.schema.encode_obs(env.spec, 0, raw, 90)
            obs.pop("task_id")
            obs["episode_id"] = "episode"
            response = p.act(obs)
            applied = []
            for cmd in engine.schema.parse_action(response):
                before = env.target.copy()
                env.render = False
                env.step(cmd)
                applied.append(np.r_[env.target - before, cmd.gripper])
            replay = np.asarray(applied, dtype="<f8")
            if replay.tobytes() != recorded[:4].tobytes():
                raise ValueError(
                    f"First four applied GPU commands differ on {case['seed']}"
                )
            results.append(
                {
                    "seed": case["seed"],
                    "verified_first_rows": 4,
                    "first_four_applied_sha256": hashlib.sha256(
                        replay.tobytes()
                    ).hexdigest(),
                    "all_applied_pickup_row_count": len(trace_rows),
                    "nonzero_joint_pickup_rows": int(
                        np.count_nonzero(np.max(abs(trace_rows[:, :6]), axis=1) > 1e-7)
                    ),
                    "all_applied_pickup_sha256": hashlib.sha256(
                        trace_rows.tobytes()
                    ).hexdigest(),
                    "deterministic_rows": len(recorded) - len(trace_rows),
                }
            )
        finally:
            env.close()
            p.close()
    out.write_text(
        json.dumps(
            {
                "cases": results,
                "verified_first_rows": 4 * len(results),
                "applied_pickup_rows": sum(
                    r["all_applied_pickup_row_count"] for r in results
                ),
                "nonzero_joint_pickup_rows": sum(
                    r["nonzero_joint_pickup_rows"] for r in results
                ),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    audit(**vars(p.parse_args()))
