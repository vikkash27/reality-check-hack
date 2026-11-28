"""Native matched physical evaluation. Ground truth below this boundary only labels outcomes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine

from .controller import bounded, install, rotation

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "protocol.json").read_text())


def cases():
    for group in (
        "pilot_train",
        "curriculum_train",
        "fresh_train",
        "washer_test",
        "bolt_test",
        "fixture_test",
    ):
        for i, seed in enumerate(PLAN[group]):
            if group == "pilot_train":
                room = PLAN["pilot_rooms"][str(seed)]
            elif group == "curriculum_train":
                room = PLAN["rooms"][(i + 1) % 4]
            else:
                room = PLAN["rooms"][i % len(PLAN["rooms"])]
            task = (
                "bolt_and_nut_to_fixture" if group == "fixture_test" else "bolt_to_tray"
            )
            yield group, seed, room, task


def run(arguments):
    import cv2
    from transfer_dispatch.policy import TransferDispatchPolicy

    cv2.setNumThreads(1)
    group, seed, room, task, mode, root = arguments
    path = root / mode / str(seed)
    path.mkdir(parents=True, exist_ok=False)
    eng = engine.load()
    if (eng.dir.parent / "PUBLISHED_FROM").read_text().strip() != PLAN["pack"]:
        raise ValueError("unexpected engine revision")
    env = eng.TabletopEnv(task)
    policy = TransferDispatchPolicy()
    policy.load()
    trace = {}
    class_detail = None
    if mode != "scripted":
        from .head import load_picker

        pick, class_detail = load_picker(root, mode)

    def choose(sample):
        (path / "wrist.jpg").write_bytes(sample["jpeg"])
        offset = np.zeros(2) if mode == "scripted" else pick(sample)
        trace.update(
            step=env.step_count,
            **{k: v for k, v in sample.items() if k != "jpeg"},
            correction_local_m=offset.tolist(),
            original_xy_m=np.asarray(arm.tray).tolist(),
            held_world_xyz_m=env.part_pose("washer")[0].tolist(),
            palm_base_xyz_m=obs["proprio"]["ee_pos"],
        )
        return offset

    install(policy, choose)
    arm = policy.original.baseline.executor.washer
    action_hash = hashlib.sha256()
    state_hash = hashlib.sha256()
    first_met = {}
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = True
        observation = env.reset(seed, options={"profile": "public", "room": room})
        initial = env.state_hash()
        while True:
            t = env.step_count
            wire = eng.schema.encode_obs(env.spec, t, observation, 90)
            obs = {
                k: wire[k]
                for k in (
                    "schema_version",
                    "step",
                    "instruction",
                    "images",
                    "goal",
                    "proprio",
                )
            }
            obs["episode_id"] = f"physical-{task}-{seed}"
            response = policy.act(obs)
            capture = trace.get("step") == t
            before = env.target.copy()
            actions = eng.schema.parse_action(response)
            for i, action in enumerate(actions):
                env.render = i + 1 == len(actions)
                previous = env.target.copy()
                result = env.step(action)
                row = np.r_[env.target - previous, action.gripper].astype("<f8")
                action_hash.update(row.tobytes())
                state_hash.update(env.state_hash().encode())
                if capture and i == 0:
                    trace.update(
                        proposed_row=[*action.values, action.gripper],
                        executed_row=row.tolist(),
                        executed_xy_m=arm.tray.tolist(),
                    )
                if result.done:
                    break
            if capture:
                trace["executed_chunk_dq"] = (env.target - before).tolist()
            for goal in env.last_eval.goals:
                if goal.met:
                    first_met.setdefault(goal.goal.part, env.step_count)
            if result.done:
                break
            observation = result.obs
        goals = env.last_eval.goals
        record = dict(
            group=group,
            task=task,
            seed=seed,
            room=room,
            initial=initial,
            executed_actions=action_hash.hexdigest(),
            state_sequence=state_hash.hexdigest(),
            success=bool(result.success),
            score=float(result.score),
            steps=env.step_count,
            protective_stop=env.protective_stop,
            wrong_seats=[g.wrong_seat for g in goals if g.wrong_seat],
            decoys_clear=env.last_eval.decoys_clear,
            first_met=first_met,
            observation=trace,
            mode=mode,
            loaded_head=class_detail,
        )
        if trace:
            delta = np.asarray(env.seats["tray"].xy) - env.part_pose("washer")[0][:2]
            record.update(
                final_tray_error_world_m=delta.tolist(),
                target_local_m=bounded(rotation(trace["heading"]).T @ delta).tolist()
                if not result.success
                else [0.0, 0.0],
            )
        (path / "result.json").write_text(json.dumps(record, allow_nan=False, indent=2))
        print(mode, group, seed, result.success, round(result.score, 2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "mode",
        choices=("scripted", "flux", "rgb", "rgb_only", "train_mean", "zero", "random"),
    )
    p.add_argument(
        "--groups",
        nargs="+",
        default=[
            "pilot_train",
            "fresh_train",
            "washer_test",
            "bolt_test",
            "fixture_test",
        ],
    )
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    jobs = [
        (*c, a.mode, a.root)
        for c in cases()
        if c[0] in a.groups
        and not (a.root / a.mode / str(c[1]) / "result.json").exists()
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, jobs))
