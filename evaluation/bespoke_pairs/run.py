"""Run a pinned from-scratch participant on matched native scenes and retain all seven outputs."""

import argparse
import base64
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

CODE = "584f39fa0507e0676a8cf2ee47b66126cbf7304d"
SOURCE = "419da748f6d5532e891b351d3da8df7a4cfa9a0de51ca290b47c571914801a35"
WEIGHT = "1519d5a92b101a725117af68a741c61136ba52d6fbba5e2a56cf70740f204afb"
PACK = "b19c5a62c68c830ffa174b880e1d592a42abd9bc"
ROLES = ("wrist", "left", "right")


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def line(file, value):
    file.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def direct_policy():
    from pure_policy import PurePolicy

    class ObservedPolicy(PurePolicy):
        def act(self, obs):
            # Observe the actual hidden head on the participant return, before decoding.
            head = []

            def profile(frame, event, _arg):
                if (
                    event == "return"
                    and frame.f_code is PurePolicy.act.__code__
                    and "rows" in frame.f_locals
                ):
                    head.append(frame.f_locals["rows"].copy())

            previous = sys.getprofile()
            sys.setprofile(profile)
            try:
                packet = super().act(obs)
            finally:
                sys.setprofile(previous)
            if len(head) != 1:
                raise ValueError("A fresh request must produce one raw action head")
            logits = head[0]
            decoded = np.column_stack(
                [
                    np.clip(np.tanh(logits[:, :6]) * 0.05, -0.018, 0.018),
                    1 / (1 + np.exp(-np.clip(logits[:, 6], -30, 30))),
                ]
            )
            self.last_trace = {
                "raw_head": logits.tolist(),
                "decoded_model": decoded.tolist(),
                "wire_rows": [[*a["values"], a["gripper"]] for a in packet["actions"]],
            }
            return packet

    return ObservedPolicy()


def paired_scene(target):
    """The two requests differ only in instruction and which part the native goal stages."""
    locations = (
        ("bolt", "bolt_m24x70", [0.730, -0.268], -32),
        ("washer", "washer_m20", [0.606, -0.311], 18),
    )
    return {
        "task_id": "bespoke_pair_dev",
        "kind": "tabletop",
        "visibility": "public",
        "instructions": [f"Place the {target} into the tray."],
        "parts": [
            {
                "id": name,
                "part": asset,
                "spawn": {
                    "xy": xy,
                    "jitter": [0, 0],
                    "yaw_deg": yaw,
                    "yaw_jitter_deg": 0,
                    "pose": "lying",
                },
            }
            for name, asset, xy, yaw in locations
        ],
        "goals": [{"part": target, "seat": "tray"}],
        "ordered": False,
    }


def trial(target, ordinal, args):
    from rc_engine import schema
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv

    from evaluation.learned_force_diagnostic.trace import instrument, summarize, wrapped

    spec = paired_scene(target)
    label = f"bespoke_pair_{target}"
    env = TabletopEnv(TableTask.from_pack(spec))
    if args.actor == "endpoint":
        from evaluation.bespoke_pairs.endpoint_trace import make_observed_policy

        policy = make_observed_policy(args.source, args.weights)
    elif args.actor == "torch-direct":
        from evaluation.bespoke_pairs.pure_vla_trace import make_observed_policy

        policy = make_observed_policy(args.source, args.weights, args.checkpoint_sha)
    else:
        policy = direct_policy()

    def observation():
        env.render = True
        raw = env._obs()
        env.render = False
        return schema.encode_obs(env.spec, env.step_count, raw, 90)

    wall = time.perf_counter()
    episode = "from-scratch-pair"
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = True
        env.reset(args.seed, options={"profile": "public", "room": args.room})
        assert env.enforce_safety_stop
        obs = observation()
        initial = {
            "physics": env.state_hash(),
            "proprio": digest(obs["proprio"]),
            "images": {
                k: sha256(base64.b64decode(obs["images"][k])).hexdigest() for k in ROLES
            },
            "goal": {
                k: sha256(base64.b64decode(obs["goal"][k])).hexdigest() for k in ROLES
            },
        }
        rows = instrument(env)
        scaled = {}
        violations = set()
        requests = 0
        act_s = 0.0
        end = "step_limit"
        result = None
        captured = set()
        start_xyz = {p.name: env.part_pose(p.name)[0].copy() for p in env.task.parts}
        moved = {p.name: 0.0 for p in env.task.parts}
        target_contacts = {}
        peak_lift = {p.name: 0.0 for p in env.task.parts}
        case_dir = args.out / f"case-{target}"
        case_dir.mkdir()
        write(
            case_dir / "start.json",
            {"task": spec, "seed": args.seed, "room": args.room, "initial": initial},
        )
        with (
            (args.out / "journals" / f"episode-{ordinal}.jsonl").open("w") as journal,
            (case_dir / "requests.jsonl").open("w") as calls,
            (case_dir / "ticks.jsonl").open("w") as ticks,
            wrapped(policy) as request,
        ):
            request(dict(obs, episode_id="warmup"))
            line(
                journal,
                {
                    "type": "episode_start",
                    "task_id": label,
                    "seed": args.seed,
                    "episode_id": episode,
                    "camera_configuration": "three_view",
                    "journal_format": 3,
                    "journal_images": "every:16",
                },
            )
            line(
                journal,
                {
                    "type": "reset",
                    "response": {"episode_id": episode, "step": 0, "observation": obs},
                },
            )
            captured.add(0)
            while env.step_count < 1200:
                begin = env.step_count
                if begin // 16 > max(captured) // 16:
                    line(
                        journal,
                        {
                            "type": "policy_request",
                            "step": begin,
                            "body": json.dumps(dict(obs, episode_id=episode)),
                        },
                    )
                    captured.add(begin)
                before = time.perf_counter()
                try:
                    packet = request(dict(obs, episode_id=episode))
                except TimeoutError:
                    act_s += time.perf_counter() - before
                    requests += 1
                    end = "act_budget_exceeded"
                    break
                duration = time.perf_counter() - before
                act_s += duration
                requests += 1
                actions = schema.parse_action(packet)
                trace = policy.last_trace
                raw_head = np.array(trace["raw_head"])
                wire = np.array([[*a.values, a.gripper] for a in actions])
                np.testing.assert_array_equal(wire, trace["wire_rows"])
                if args.actor == "direct":
                    np.testing.assert_array_equal(wire, trace["decoded_model"])
                line(
                    calls,
                    {
                        "step": begin,
                        **trace,
                        "act_seconds": duration,
                        "instruction": obs["instruction"],
                    },
                )
                if act_s > 60:
                    end = "act_budget_exceeded"
                    break
                for n, action in enumerate(actions):
                    env.render = False
                    result = env.step(action)
                    row = rows[-1]
                    applied = np.subtract(
                        row["commanded_after"], row["commanded_before"]
                    ).tolist()
                    row.update(
                        chunk_start=begin,
                        chunk_index=n,
                        raw_head=(
                            raw_head if raw_head.ndim == 1 else raw_head[n]
                        ).tolist(),
                        decoded=wire[n].tolist(),
                        applied=[*applied, action.gripper],
                    )
                    for key, num in row["scaled"].items():
                        scaled[key] = scaled.get(key, 0) + num
                    for part, displacement in moved.items():
                        xyz = np.asarray(row["post"]["parts_xyz"][part])
                        moved[part] = max(
                            displacement,
                            float(np.linalg.norm(xyz - start_xyz[part]) * 1000),
                        )
                        peak_lift[part] = max(
                            peak_lift[part], float((xyz[2] - start_xyz[part][2]) * 1000)
                        )
                    for part in env._contact_parts():
                        target_contacts.setdefault(part, env.step_count)
                    violations.update(env.last_eval.violations)
                    line(ticks, row)
                    if result.done:
                        end = (
                            "protective_stop"
                            if env.protective_stop
                            else ("success" if result.success else "step_limit")
                        )
                        break
                line(
                    journal,
                    {
                        "type": "step",
                        "step": begin,
                        "task_id": label,
                        "seed": args.seed,
                        "action": packet,
                        "applied": env.step_count - begin,
                        "done": result.done,
                        "success": result.success,
                        "act_ms": {"total": duration * 1000},
                        "state_hash": env.state_hash(),
                    },
                )
                obs = observation()
                if result.done:
                    break
            line(
                journal,
                {
                    "type": "final_observation",
                    "step": env.step_count,
                    "observation": obs,
                },
            )
            line(
                journal,
                {
                    "type": "episode_end",
                    "steps": env.step_count,
                    "outcome": end,
                    "policy_seconds": act_s,
                    "safety_peaks": env.safety_peaks,
                },
            )
        final_evaluation = env.last_eval or env.evaluate()
        goals = [
            {
                "part": g.goal.part,
                "seat": g.goal.seat,
                "met": g.met,
                "released": g.released,
                "at_rest": g.at_rest,
                "wrong_seat": g.wrong_seat,
            }
            for g in final_evaluation.goals
        ]
        bodies = {p: env.model.body(env.part_body[p]).name for p in moved}
        first_gripper_part = {
            p: next(
                (
                    r["step"]
                    for r in rows
                    if any(c["other_body"] == body for c in r["contacts"])
                ),
                None,
            )
            for p, body in bodies.items()
        }
        answer = dict(
            task=label,
            wire_task=obs["task_id"],
            requested=target,
            instruction=obs["instruction"],
            seed=args.seed,
            room=args.room,
            steps=env.step_count,
            score=result.score if result else 0.0,
            success=bool(result and result.success),
            end_reason=end,
            initial=initial,
            first_robot_part_contact=target_contacts,
            first_gripper_part_contact=first_gripper_part,
            peak_lift_mm=peak_lift,
            max_movement_mm=moved,
            protective_stop=env.protective_stop,
            safety_peaks=env.safety_peaks,
            scaled=scaled,
            violations=sorted(violations),
            goals=goals,
            act={"total_s": act_s, "calls": requests},
            elapsed_s=time.perf_counter() - wall,
            camera_steps=sorted(captured | {env.step_count}),
            **summarize(rows),
        )
        write(case_dir / "result.json", answer)
        print(
            json.dumps(
                {
                    k: answer[k]
                    for k in (
                        "task",
                        "steps",
                        "score",
                        "end_reason",
                        "first_gripper_part_contact",
                        "peak_lift_mm",
                    )
                }
            ),
            flush=True,
        )
        return answer
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pack", "source", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--actor", choices=("direct", "endpoint", "torch-direct"), default="direct"
    )
    p.add_argument(
        "--checkpoint-sha", help="Expected full model.pt SHA256 for torch-direct"
    )
    p.add_argument("--seed", type=int, default=18493012)
    p.add_argument("--room", default="industrial_bay")
    args = p.parse_args()
    os.environ.update(
        RC_SAFETY_STOP="enforce",
        RC_WEIGHTS_DIR=str(args.weights.resolve()),
        RC_RENDER_OFFSAMPLES="0",
    )
    os.environ.setdefault("MUJOCO_GL", "cgl")
    sys.path[:0] = [
        str(args.pack / "engine"),
        str(args.pack / "starter/rc_sdk"),
        str(args.source),
    ]
    if args.actor == "endpoint":
        from evaluation.bespoke_pairs.endpoint_trace import validate_pins

        provenance = validate_pins(args.source, args.weights)
    elif args.actor == "torch-direct":
        from evaluation.bespoke_pairs.pure_vla_trace import validate_pins

        provenance = validate_pins(args.source, args.weights, args.checkpoint_sha)
    else:
        assert (
            sha256((args.source / "pure_policy.py").read_bytes()).hexdigest() == SOURCE
        )
        assert sha256((args.weights / "policy.npz").read_bytes()).hexdigest() == WEIGHT
        provenance = {
            "git_sha": CODE,
            "source_sha256": SOURCE,
            "weights_sha256": WEIGHT,
            "fit": json.loads((args.weights / "fit.json").read_text()),
        }
    assert (args.pack / "PUBLISHED_FROM").read_text().strip() == PACK
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "journals").mkdir()
    rows = [trial(target, i, args) for i, target in enumerate(("bolt", "washer"), 1)]
    a, b = rows
    assert a["wire_task"] == b["wire_task"] and a["instruction"] != b["instruction"]
    for key in ("physics", "images", "proprio"):
        assert a["initial"][key] == b["initial"][key], f"Different {key} reset"
    assert a["initial"]["goal"] != b["initial"]["goal"]
    report = {
        "name": f"Bespoke from-scratch {args.actor}, physical bolt and washer request pair",
        "episodes": rows,
        "protocol": {
            "execution": "Mac native CPU development pair",
            "act_budget_s": 60,
            "max_steps": 1200,
            "profile": "public",
            "safety_stop": "enforce",
            "official_submission": False,
            "pack": PACK,
        },
        "provenance": provenance,
    }
    write(args.out / "report.json", report)


if __name__ == "__main__":
    main()
