"""Collect the frozen RGB teacher's public observation windows and native physics journal."""

import argparse
import base64
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine

from .common import HERE, PACK, ROLES, SIZES, check_participant, dump, external, sha


def new_env(eng, case, size, render):
    from rc_engine.tasks.tabletop import TableTask

    env = eng.TabletopEnv(TableTask.from_pack(case["specs"][str(size)]))
    if not env.enforce_safety_stop:
        raise RuntimeError("Expected enforced safety")
    env.configure_episode("three_view", 1200, None)
    env.render = render
    raw = env.reset(case["seed"], options={"profile": "public", "room": case["room"]})
    if env._room_switch.shown != case["room"]:
        raise ValueError("Wrong room")
    return env, raw


def save_views(root, prefix, group):
    hashes = {}
    for role in ROLES:
        data = base64.b64decode(group[role], validate=True)
        (root / f"{prefix}-{role}.jpg").write_bytes(data)
        hashes[role] = hashlib.sha256(data).hexdigest()
    return hashes


def source_label(diag, centers, requested):
    plans = diag["placements"]
    if len(plans) != 1:
        return {"status": "no unique plan", "reason": diag.get("grounding_reason")}
    xy = np.asarray(plans[0]["source_xy"])
    errors = {k: float(np.linalg.norm(xy - pos[:2])) for k, pos in centers.items()}
    matches = [k for k, v in errors.items() if v <= 0.035]
    status = (
        "ambiguous"
        if len(matches) != 1
        else "correct"
        if matches[0] == requested
        else "wrong source"
    )
    return {"status": status, "distance_m": errors, "predicted": plans[0]}


def measured(raw):
    return np.r_[raw.joint_pos, raw.gripper]


def run_case(case, size, folder, eng, policy, reserved):
    env, raw = new_env(eng, case, size, True)
    try:
        reset = env.state_hash()
        if reset in reserved:
            raise ValueError("Reserved reset fingerprint")
        target_name = f"m{size}"
        centers = {p: env.part_pose(p)[0].copy() for p in env.part_body}
        posture = {
            p: "lying" if abs(env.part_pose(p)[1][2, 2]) > 0.7 else "on_edge"
            for p in centers
        }
        images = folder / "jpeg"
        images.mkdir(exist_ok=True)
        states, targets, hashes = [measured(raw)], [env.target.copy()], []
        requests, applied, phases, calls = [], [], [], []
        contacts, lifts = Counter(), Counter()
        while True:
            t = env.step_count
            wire = eng.schema.encode_obs(env.spec, t, raw, 90)
            packet = {
                k: wire[k] for k in ("step", "images", "goal", "proprio", "instruction")
            }
            packet["episode_id"] = "anonymous"
            current = save_views(images, str(t), packet["images"])
            if t == 0:
                initial = {
                    "images": current,
                    "goal": save_views(images, "goal", packet["goal"]),
                    "proprio": packet["proprio"],
                    "physics": reset,
                }
            response = policy.act(packet)
            diag = policy.diagnostics()
            if t == 0:
                selection = source_label(diag, centers, target_name)
            calls.append(t)
            actions = eng.schema.parse_action(response)
            for i, act in enumerate(actions):
                before = env.target.copy()
                env.render = i == len(actions) - 1
                result = env.step(act)
                raw = result.obs
                requests.append([*act.values, act.gripper])
                applied.append([*(env.target - before), act.gripper])
                targets.append(env.target.copy())
                states.append(measured(raw))
                hashes.append(env.state_hash())
                phases.append(diag["stage"])
                for name in env._contact_parts():
                    contacts[name] += 1
                    if name in centers:
                        lifts[name] = max(
                            lifts[name],
                            float(env.part_pose(name)[0][2] - centers[name][2]),
                        )
                if result.done:
                    break
            if result.done:
                break
        # Terminal state is retained, but there is no corresponding future command.
        np.savez_compressed(
            folder / "trajectory.npz",
            state=states,
            target=targets,
            requested=requests,
            action=applied,
            phase=phases,
            hashes=hashes,
            calls=calls,
        )
        final_goal = env.last_eval.goals[0]
        meta = {
            "seed": case["seed"],
            "size": size,
            "room": case["room"],
            "initial": initial,
            "instruction": wire["instruction"],
            "selection": selection,
            "settled_postures": posture,
            "positions": {k: v.tolist() for k, v in centers.items()},
            "contacts": dict(contacts),
            "max_contact_lift_m": dict(lifts),
            "success": result.success,
            "score": result.score,
            "stop": env.protective_stop,
            "hold": env.hold,
            "decoys_clear": env.last_eval.decoys_clear,
            "released": final_goal.released,
            "steps": env.step_count,
            "final_reason": diag.get("grounding_reason") or diag.get("reason"),
            "final_stage": diag["stage"],
            "trajectory_sha256": sha(folder / "trajectory.npz"),
        }
        dump(folder / "episode.json", meta)
        print(
            case["seed"],
            size,
            "success" if result.success else "failure",
            env.step_count,
            flush=True,
        )
    finally:
        env.close()


def collect(case, *, extern, output, reserved):
    import cv2

    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    source = extern.resolve() / "participant"
    sys.path.insert(0, str(source))
    import kit_choice
    from transfer_dispatch.policy import TransferDispatchPolicy

    if Path(kit_choice.__file__).resolve().parent != source:
        raise ValueError("Wrong participant import")
    # Restore the original callback across jobs in a reused process.
    original = kit_choice.nut_placement
    eng = engine.load()
    if engine.provenance(eng)["bundle_published_from"] != PACK:
        raise ValueError("Wrong engine")
    try:
        external(extern, "readout").install("rgb")
        for size in SIZES:
            folder = output / "episodes" / str(case["seed"]) / str(size)
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "episode.json").exists():
                continue
            policy = TransferDispatchPolicy()
            policy.load()
            run_case(case, size, folder, eng, policy, reserved)
    finally:
        kit_choice.nut_placement = original


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("extern", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    a = cli.parse_args()
    panel_path = HERE / "evidence/panel.json"
    plan = json.loads(panel_path.read_text())
    check_participant(a.extern / "participant")
    weights = Path(os.environ["RC_WEIGHTS_DIR"])
    a.output.mkdir(parents=True, exist_ok=True)
    settings = {
        "panel_sha256": sha(panel_path),
        "weights": {p.name: sha(p) for p in sorted(weights.iterdir()) if p.is_file()},
        "runtime": engine.provenance(engine.load()),
    }
    identity = a.output / "capture.json"
    if identity.exists() and json.loads(identity.read_text()) != settings:
        raise ValueError("Capture provenance changed")
    dump(identity, settings)
    worker = partial(
        collect,
        extern=a.extern,
        output=a.output,
        reserved=set(plan["excluded_reset_hashes"]),
    )
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(worker, plan["cases"]))


if __name__ == "__main__":
    main()
