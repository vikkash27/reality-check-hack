"""Fresh paired closed-loop trials for the independently fitted native VLA."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

# Configure the renderer before importing MuJoCo.
Path("/scratch/nvidia-egl.json").write_text(
    json.dumps(
        {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}
    )
)
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/scratch/nvidia-egl.json"
os.environ["RC_RENDER_OFFSAMPLES"] = "0"
os.environ["RC_SAFETY_STOP"] = "enforce"

import numpy as np
import torch
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from runtime import MolmoPolicy

CASES = [
    (7797100, "industrial_bay", "bolt_m24x70", "tray", "Place the bolt into the tray."),
    (7797101, "real_cell", "washer_m20", "tray", "Put the washer in the tray."),
    (7797102, "industrial_bay", "nut_m24", "tray", "Put the nut in the tray."),
    (
        7797103,
        "real_cell",
        "nut_m30",
        "hex_m30",
        "Seat the nut in its matching hex pocket.",
    ),
    (7797150, "office", None, None, "bolt_to_tray"),
    (7797152, "real_cell", None, None, "bolt_and_nut_to_fixture"),
]


def case_task(index, asset, seat, instruction):
    if asset is None:
        return instruction
    return dict(
        task_id="molmo_independent_test",
        kind="tabletop",
        visibility="public",
        instructions=[instruction],
        parts=[
            dict(
                id="part",
                part=asset,
                spawn=dict(
                    xy=[0.745 + index * 0.005, -0.257],
                    jitter=[0.008, 0.008],
                    yaw_deg=-35 + 23 * index,
                    yaw_jitter_deg=12,
                    pose="lying",
                ),
            )
        ],
        goals=[dict(part="part", seat=seat)],
        ordered=False,
    )


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def rollout(policy, seed, room, task):
    env = TabletopEnv(task if isinstance(task, str) else TableTask.from_pack(task))
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = True
        raw = env.reset(seed, options={"profile": "public", "room": room})
        wire = schema.encode_obs(env.spec, 0, raw, 90)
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
        obs["episode_id"] = "matched-start"
        reset = dict(
            physics=env.state_hash(),
            images=digest(obs["images"]),
            goal=digest(obs["goal"]),
            proprio=digest(obs["proprio"]),
        )
        initial = {p.name: env.part_pose(p.name)[0].copy() for p in env.task.parts}
        peaks = dict.fromkeys(initial, 0.0)
        target = {g.part for g in env.task.goals}
        timing = []
        journal = []
        first_contact = {}
        moves = False
        violations = set()
        motion = sha256()
        while True:
            started = time.monotonic()
            reply = policy.act(obs)
            timing.append(time.monotonic() - started)
            if sum(timing) > 60:
                return dict(
                    reset=reset,
                    seed=seed,
                    success=False,
                    end="act_budget_exceeded",
                    act_s=sum(timing),
                    steps=env.step_count,
                )
            actions = schema.parse_action(reply)
            for action in actions:
                moves |= max(abs(v) for v in action.values) > 1e-8
                before = env.target.copy()
                env.render = False
                result = env.step(action)
                motion.update(
                    np.r_[env.target - before, action.gripper].astype("<f8").tobytes()
                )
                for part in env._contact_parts():
                    first_contact.setdefault(part, env.step_count)
                for part, start in initial.items():
                    peaks[part] = max(
                        peaks[part], float(env.part_pose(part)[0][2] - start[2])
                    )
                violations.update(env.last_eval.violations)
                journal.append(
                    dict(
                        step=env.step_count,
                        applied=np.r_[env.target - before, action.gripper].tolist(),
                        joint_pos=env.data.qpos[:6].tolist(),
                        ee_pos=(env.data.site_xpos[env.tip] - [0, 0, 0.187]).tolist(),
                        contacts=list(env._contact_parts()),
                        safety=dict(env.safety_peaks),
                        part_xyz={p: env.part_pose(p)[0].tolist() for p in initial},
                    )
                )
                if result.done:
                    break
            if result.done:
                break
            env.render = True
            wire = schema.encode_obs(env.spec, env.step_count, env._obs(), 90)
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
            obs["episode_id"] = "matched-start"
        if os.environ.get("MOLMO_SAVE_FRAME_DIR"):
            import base64

            frame_dir = Path(os.environ["MOLMO_SAVE_FRAME_DIR"])
            frame_dir.mkdir(parents=True, exist_ok=True)
            env.render = True
            final_obs = schema.encode_obs(env.spec, env.step_count, env._obs(), 90)
            for view, blob in final_obs["images"].items():
                (frame_dir / f"{seed}-{view}.jpg").write_bytes(base64.b64decode(blob))
        return dict(
            reset=reset,
            seed=seed,
            room=room,
            instruction=obs["instruction"],
            success=result.success,
            score=result.score,
            initiated=moves,
            pickup=any(peaks[p] > 0.03 for p in target),
            peak_lift_mm={p: 1000 * v for p, v in peaks.items()},
            first_contact=first_contact,
            steps=env.step_count,
            act_s=sum(timing),
            act_p50_ms=float(np.percentile(timing, 50) * 1000),
            act_p95_ms=float(np.percentile(timing, 95) * 1000),
            stop=env.protective_stop,
            safety_peaks=env.safety_peaks,
            violations=sorted(violations),
            motion_sha256=motion.hexdigest(),
            journal=journal,
            final=[
                dict(
                    part=g.goal.part,
                    seat=g.goal.seat,
                    met=g.met,
                    released=g.released,
                    at_rest=g.at_rest,
                    wrong_seat=g.wrong_seat,
                )
                for g in env.last_eval.goals
            ],
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("expert", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, "/comparator")
    os.environ["RC_WEIGHTS_DIR"] = "/calibration"
    from transfer_dispatch.policy import TransferDispatchPolicy

    candidate = MolmoPolicy(args.expert)
    candidate.load()
    # Three untimed warm-ups use an existing allowed-camera observation.
    import base64

    sample = json.loads(Path("/inputs/sample/sample.json").read_text())
    warm = dict(step=0, proprio=sample["proprio"], instruction=sample["instruction"])
    for phase in ("images", "goal"):
        warm[phase] = {
            v: base64.b64encode(
                Path(f"/inputs/sample/{phase}-{v}.jpg").read_bytes()
            ).decode()
            for v in ("wrist", "left", "right")
        }
    for _ in range(3):
        candidate.act(warm)
    report = dict(
        model="e432d85f6e039edca44afb93c262f3084ab72a9c",
        base_comparator="c11228afb56e525935cc41873a57bb8172a947c1",
        expert_path=str(args.expert),
        expert_sha256=__import__("hashlib")
        .file_digest(args.expert.open("rb"), "sha256")
        .hexdigest(),
        load_s=candidate.load_s,
        warmup_call_s=candidate.calls.copy(),
        paired=[],
    )
    if os.environ.get("MOLMO_CONFIRMATION") == "1":
        from confirmation import scenarios

        selected = [
            (row["seed"], row["room"], None, None, row["group"], row["task"])
            for row in scenarios()
        ]
    else:
        selected = [
            (
                seed,
                room,
                asset,
                seat,
                instruction,
                case_task(index, asset, seat, instruction),
            )
            for index, (seed, room, asset, seat, instruction) in enumerate(CASES)
        ]
    for seed, room, asset, seat, group, task in selected:
        control = TransferDispatchPolicy()
        control.load()
        base = rollout(control, seed, room, task)
        learned = rollout(candidate, seed, room, task)
        if base["reset"] != learned["reset"]:
            raise ValueError("Unmatched evaluator start")
        report["paired"].append(
            dict(
                seed=seed,
                room=room,
                asset=asset,
                seat=seat,
                group=group,
                adaptive=base,
                learned=learned,
            )
        )
        (args.out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print("TRIAL", json.dumps(report["paired"][-1], allow_nan=False), flush=True)
    report["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "DONE",
        json.dumps(
            dict(
                load_s=report["load_s"],
                warmup=report["warmup_call_s"],
                completed=len(report["paired"]),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
