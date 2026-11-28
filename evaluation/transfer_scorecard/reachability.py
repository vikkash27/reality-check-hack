"""Verify staged goal holds and safe arm access for each evaluator-only layout."""

import argparse
import math
import os
from pathlib import Path

from evaluation.transfer_scorecard.launch import file_hash, read_suite, write_json
from evaluation.transfer_scorecard.worker import engine_imports, make_environment


def approach(env, position, pad_height):
    """Find a top-down gripper waypoint inside the stock safety box."""
    import mujoco
    import numpy as np
    from data_pipeline.sim.teacher import frame_from_x, rot_error, rotation_angle

    scratch = mujoco.MjData(env.model)
    model, tip = env.model, env.tip
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    low, high = env.ctrl_range[:6].T
    target = position + np.array((0.0, 0.0, pad_height))
    for yaw in (0.0, math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4,
                3 * math.pi / 4, -3 * math.pi / 4, math.pi):
        orientation = frame_from_x(np.array((math.cos(yaw), math.sin(yaw), 0.0)))
        q = env.target.copy()
        for _ in range(100):
            scratch.qpos[:6] = q
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            rotation = scratch.site_xmat[tip].reshape(3, 3)
            error = target - scratch.site_xpos[tip]
            distance = float(np.linalg.norm(error))
            angle = rotation_angle(rotation, orientation)
            if distance < 0.002 and angle < 0.04:
                if env._box.check(scratch) is None:
                    return {"position_error_m": distance, "orientation_error_rad": angle, "yaw_rad": yaw}
                break
            mujoco.mj_jacSite(model, scratch, jacp, jacr, tip)
            jacobian = np.vstack((jacp[:, :6], jacr[:, :6]))
            update = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 1e-4 * np.eye(6),
                np.r_[error, rot_error(rotation, orientation)],
            )
            q = np.clip(q + np.clip(update, -0.25, 0.25), low, high)
    return None


def check_case(case, definition):
    import mujoco
    from rc_engine.schema import JointDelta

    env = make_environment(case, definition)
    try:
        env.reset(case["seed"], options={"profile": "public", "room": case["room"]})
        # Staged outcomes are a scorer/geometry test. They never enter the policy bank.
        env.render = False
        slots = env._tray_slots()
        start = env.evaluate()
        proof = []
        stationary = JointDelta((0.0,) * 6, 1.0)
        for goal in env.task.goals:
            pick, _ = env.part_pose(goal.part)
            place, orientation = env.seated_pose(goal, *slots.get(goal.part, (0, 1)))
            depth = 0.26 if not goal.seat else 0.20
            pick_pose = approach(env, pick, 0.18)
            place_pose = approach(env, place, depth)
            proof.append({"part": goal.part, "pick_approach": pick_pose, "place_approach": place_pose})
            env._set_part(env.data, goal.part, place, orientation)
            mujoco.mj_forward(env.model, env.data)
            for _ in range(8):
                result = env.step(stationary)
                if result.done:
                    break
        end = env.evaluate()
        return {
            **case, "reset_success": start.success_now, "staged_success": result.success,
            "finished_score": result.score, "order_ok": end.order_ok,
            "decoys_clear": end.decoys_clear, "goals_met": end.goals_met,
            "approaches": proof, "violations": end.violations,
            "enforced_stop": env.protective_stop,
        }
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("suite", "pack", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args(argv)
    suite, definitions, _ = read_suite(args.suite)
    if (args.pack / "PUBLISHED_FROM").read_text().strip() != suite["pack"]:
        raise ValueError("Reachability must use the same participant pack as the scored bank.")
    engine_imports(args.pack.resolve())
    os.environ["RC_SAFETY_STOP"] = "measure"
    rows = [check_case(case, definitions.get(case["task"])) for case in suite["cases"]]
    write_json(args.output, {"suite_sha256": file_hash(args.suite), "rows": rows})
    return int(any(row["reset_success"] or not row["staged_success"] or not row["order_ok"]
                   or not row["decoys_clear"] or any(not goal["pick_approach"] or not goal["place_approach"]
                                                     for goal in row["approaches"])
                   for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
