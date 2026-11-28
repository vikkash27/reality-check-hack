"""Bounded perturbations at approach decision boundaries on frozen training layouts."""

import base64
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from training.act_bolt.data import rgb
from training.act_bolt.spec import CAMERAS, HORIZON

from data_pipeline.public_curriculum import collect as stock


def packet_at(engine, env, raw):
    packet = engine.schema.encode_obs(env.spec, env.step_count, raw, 90)
    packet.pop("task_id")
    packet["episode_id"] = "episode"
    return packet


def pad_ids(env):
    ids = {
        i
        for i in range(env.model.ngeom)
        if (env.model.geom(i).name or "").endswith(("left_pad1", "right_pad1"))
    }
    if len(ids) != 2:
        raise ValueError("Expected two finger pads")
    return ids


def contact(env, pads, name):
    touching = set()
    for c in env.data.contact[: env.data.ncon]:
        if c.dist <= 0:
            for pad, part in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if pad in pads and env._geom_part.get(part) == name:
                    touching.add(pad)
    return len(touching)


def branch(seed, dest):
    cases = json.loads(
        (Path(os.environ["CORRECTION_SOURCE"]) / "cases.json").read_bytes()
    )
    case = cases[str(seed)]
    engine, cls = stock.runtime()
    policy = cls()
    policy.load()
    env = stock.make_env(engine, case)
    start = time.monotonic()
    try:
        env.render = True
        raw = stock.reset(env, case)
        name = env.task.goals[0].part
        parts = stock.layout(env)["parts"]
        if parts.keys() != case["initial_parts"].keys():
            raise ValueError("Wrong parts")
        for part, expected in case["initial_parts"].items():
            for k in ("xyz", "rot"):
                np.testing.assert_allclose(
                    parts[part][k], expected[k], atol=1e-6, rtol=0
                )
        initial_z = parts[name]["xyz"][2]
        pads = pad_ids(env)
        sign = (-1, 1)[case["ordinal"] % 2]
        perturb_call = case["ordinal"] % 3
        report = {
            "parent": case["parent"],
            "seed": seed,
            "room": case["room"],
            "dx_m": case["dx_m"],
            "source_trajectory": case["trajectory_sha256"],
            "source_reset_hash": case["initial_hash"],
            "reset_hash": env.state_hash(),
            "signed_offset_rad": sign * 0.06,
            "correction_step": None,
            "two_pad": None,
            "two_pad_lift_10mm": None,
            "two_pad_lift_55mm": None,
        }
        frames, applied, levels = [], [], []
        call = 0
        while True:
            step = env.step_count
            packet = packet_at(engine, env, raw)
            response = policy.act(packet)
            bolt = policy.original.baseline.executor.bolt
            approach = bolt.stage in (
                "approach",
                "descend",
                "head_approach",
                "head_descend",
                "close",
                "head_close",
            )
            commands = engine.schema.parse_action(response)
            perturb = call == perturb_call
            if perturb and (not approach or any(c.gripper < 0.9 for c in commands)):
                break
            if perturb:
                predicted_target = bolt.command.copy()
                report["unperturbed_chunk_target"] = predicted_target.tolist()
            corrective = report["correction_step"] is not None
            if corrective and approach and all(c.gripper >= 0.9 for c in commands):
                frames.append(
                    (
                        step,
                        [*raw.joint_pos, raw.gripper],
                        [base64.b64decode(packet["images"][r]) for r in CAMERAS],
                    )
                )
            for j, command in enumerate(commands):
                if perturb:
                    from dataclasses import replace

                    delta = np.asarray(command.values).copy()
                    delta[0] += sign * 0.06 / len(commands)
                    command = replace(command, values=delta.tolist())
                before = env.target.copy()
                env.render = j == len(commands) - 1
                result = env.step(command)
                raw = result.obs
                applied.append(np.r_[env.target - before, command.gripper])
                levels.append(corrective and approach)
                touching = contact(env, pads, name)
                lift = float(env.part_pose(name)[0][2] - initial_z)
                if corrective and touching == 2:
                    for key, threshold in (
                        ("two_pad", -1),
                        ("two_pad_lift_10mm", 0.010),
                        ("two_pad_lift_55mm", 0.055),
                    ):
                        if lift >= threshold and report[key] is None:
                            report[key] = int(env.step_count)
                    if report["two_pad_lift_55mm"] is not None:
                        report["lift_m"] = lift
                if result.done or report["two_pad_lift_55mm"] is not None:
                    break
            if perturb and not result.done:
                report["correction_step"] = int(env.step_count)
                report["applied_handoff_target"] = env.target.tolist()
                report["target_displacement_rad"] = float(
                    np.linalg.norm(env.target - predicted_target)
                )
                report["measured_target_gap_rad"] = float(
                    np.linalg.norm(env.target - raw.joint_pos)
                )
                np.testing.assert_allclose(
                    env.target - predicted_target,
                    [sign * 0.06, 0, 0, 0, 0, 0],
                    atol=1e-8,
                )
                bolt.command = env.target.copy()
            if (
                result.done
                or report["two_pad_lift_55mm"] is not None
                or bolt.stage in ("retry", "missing", "finished")
            ):
                break
            call += 1
        rows = [
            (f, state, jpegs)
            for f, state, jpegs in frames
            if len(levels) >= f + HORIZON and all(levels[f : f + HORIZON])
        ]
        admitted = bool(
            rows and report["two_pad_lift_55mm"] and not env.protective_stop
        )
        report.update(
            admitted=admitted,
            windows=len(rows) if admitted else 0,
            stop=env.protective_stop,
            seconds=time.monotonic() - start,
            steps=int(env.step_count),
        )
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        if admitted:
            args = {
                "images": np.stack([[rgb(b) for b in j] for _, _, j in rows]),
                "state": np.array([s for _, s, _ in rows], dtype="f4"),
                "action": np.array(
                    [applied[f : f + HORIZON] for f, _, _ in rows], dtype="f4"
                ),
                "frames": np.array([f for f, _, _ in rows]),
                "seeds": np.full(len(rows), seed),
            }
            for f, _, jpegs in rows:
                for role, jpeg in zip(CAMERAS, jpegs, strict=True):
                    args[f"{f}-{role}.jpg"] = np.frombuffer(jpeg, dtype="u1")
            file = dest / f"{seed}.npz"
            with file.open("xb") as writer:
                np.savez_compressed(writer, **args)
            report["windows_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        with (dest / f"{seed}.json").open("x") as f:
            json.dump(report, f, indent=2)
        return report
    finally:
        env.close()


if __name__ == "__main__":
    import sys

    print(json.dumps(branch(int(sys.argv[1]), sys.argv[2])), flush=True)
