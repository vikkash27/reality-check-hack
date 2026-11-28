"""One whole episode. Simulator state is used only for evaluation after policy dispatch."""

import argparse
import base64
import hashlib
import importlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ROOMS = ("office", "workshop", "real_cell", "industrial_bay")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def environment(engine, route, yaw):
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv

    if route in ("public", "tray"):
        return TabletopEnv(
            "bolt_to_tray" if route == "tray" else "bolt_and_nut_to_fixture"
        )
    if route == "m36":
        parts = [
            {
                "id": name,
                "part": "nut_" + name,
                "spawn": {
                    "xy": xy,
                    "jitter": [0.016, 0.018],
                    "yaw_jitter_deg": 28,
                    "pose": "lying",
                },
            }
            for name, xy in (("m24", [0.82, -0.10]), ("m36", [0.74, -0.27]))
        ]
        return TabletopEnv(
            TableTask.from_pack(
                {
                    "task_id": "lab_kit_choice",
                    "kind": "tabletop",
                    "visibility": "public",
                    "instructions": ["Place the larger nut in its matching pocket."],
                    "parts": parts,
                    "spawn_swap": True,
                    "goals": [{"part": "m36", "seat": "hex_m36"}],
                    "decoys": [
                        {"part": "m24", "not_in": ["hex_m24", "hex_m30", "hex_m36"]}
                    ],
                }
            )
        )
    spec = json.loads(
        (engine / "rc_engine/assets/tasks/bolt_and_nut_to_fixture.json").read_text()
    )
    spec["task_id"] = "authored_m16_order"
    spec["ordered"] = True
    if route in ("crowded_bolt", "crowded_nut"):
        # Author a harder laydown with the same public parts and native settle.
        spec["parts"][1]["spawn"]["xy"][1] = -0.290
        for part in spec["parts"][:2]:
            part["spawn"]["jitter"] = [0.015, 0.015]
        route = "leaning_bolt" if route == "crowded_bolt" else "leaning_nut"
    if route in ("leaning_bolt", "leaning_nut"):
        spec["parts"][0]["spawn"]["pose"] = "leaning"
        route = "bolt_first" if route == "leaning_bolt" else "nut_first"
    bolt = "insert the smaller bolt into its matching hole"
    nut = "seat the nut in its matching hex pocket"
    order = [bolt, nut] if route == "bolt_first" else [nut, bolt]
    if route == "nut_first":
        spec["goals"].reverse()
    spec["instructions"] = ["First " + order[0] + ", then " + order[1] + "."]
    spec["parts"][0]["spawn"]["yaw_deg"] = yaw
    return TabletopEnv(TableTask.from_pack(spec))


def run(source, route, seed, room, yaw, frames=None):
    from rc_engine import cell, schema

    engine = Path(os.environ["RC_ENGINE_DIR"])
    assert (engine.parent / "PUBLISHED_FROM").read_text().strip() == PACK
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())[
        "entry_point"
    ].split(":")
    policy = getattr(importlib.import_module(module), name)()
    policy.load()
    env = environment(engine, route, yaw)
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = True
        raw = env.reset(seed, options={"profile": "public", "room": room})
        assert env._room_switch.shown == room
        initial = {k: env.part_pose(k)[0] for k in env.part_body}
        row = {
            "route": route,
            "seed": seed,
            "room": room,
            "yaw": yaw,
            "state": env.state_hash(),
            "stages": [],
            "checkpoints": [],
        }
        acthash = hashlib.sha256()
        contacts, movement, limits, first_met = Counter(), Counter(), Counter(), {}
        partner_contacts = 0
        fixture_id = env.model.body("fixture").id
        fixture_geoms = env.model.geom_bodyid == fixture_id
        bolt_geoms = env.model.geom_bodyid == env.part_body.get("small_bolt", -1)
        fixture_contact_steps = 0
        elapsed = 0.0
        seen_nut = False
        while True:
            step = env.step_count
            obs = schema.encode_obs(env.spec, step, raw, 90)
            packet = {
                k: obs[k] for k in ("step", "images", "goal", "proprio", "instruction")
            }
            packet["episode_id"] = "anonymous"
            if step == 0:
                row.update(
                    images=digest([packet["images"], packet["goal"]]),
                    instruction=packet["instruction"],
                )
                if "small_bolt" in initial:
                    row["initial_axis"] = (
                        env.bolt_points("small_bolt")["axis"].round(5).tolist()
                    )
            start = time.perf_counter()
            response = policy.act(packet)
            elapsed += time.perf_counter() - start
            acthash.update(bytes.fromhex(digest(response)))
            stage = policy.diagnostics()["stage"]
            changed = not row["stages"] or row["stages"][-1][1] != stage
            if changed:
                row["stages"].append([step, stage])
            if "small_bolt" in initial and "bolt" in stage and "/" in stage:
                phase = stage.split("/")[-1]
                if (
                    phase in ("orient", "pivot", "align", "insert", "open", "retreat")
                    and changed
                ):
                    skill = policy.original.active
                    seat = env.seats["bore_m16"]
                    points = env.bolt_points("small_bolt")
                    p = packet["proprio"]
                    from kinematics import arm

                    palm, rot, _ = arm(np.array(p["joint_pos"]))
                    tip = points["tip"] - [0, 0, cell.BASE_Z]
                    row["checkpoints"].append(
                        {
                            "step": step,
                            "phase": phase,
                            "tip_minus_seat_mm": (
                                (points["tip"] - [*seat.xy, seat.top_z]) * 1000
                            )
                            .round(2)
                            .tolist(),
                            "tip_palm_mm": ((rot.T @ (tip - palm)) * 1000)
                            .round(2)
                            .tolist(),
                            "axis_palm": (rot.T @ points["axis"]).round(4).tolist(),
                            "hole_error_mm": ((skill.hole - seat.xy) * 1000)
                            .round(2)
                            .tolist(),
                            "measured_tip_mm": (
                                getattr(skill, "measured_tip", np.array([])) * 1000
                            )
                            .round(2)
                            .tolist(),
                            "gripper": p["gripper"],
                            "tilt_deg": round(
                                float(
                                    np.rad2deg(
                                        np.arccos(np.clip(points["axis"][2], -1, 1))
                                    )
                                ),
                                2,
                            ),
                        }
                    )
                    if frames:
                        frames.mkdir(exist_ok=True, parents=True)
                        (frames / f"{seed}-{phase}.jpg").write_bytes(
                            base64.b64decode(packet["images"]["wrist"])
                        )
            actions = schema.parse_action(response)
            for i, action in enumerate(actions):
                env.render = i == len(actions) - 1
                result = env.step(action)
                touched = env._contact_parts()
                contacts.update(touched)
                if "bolt" in stage and stage.split("/")[-1] in (
                    "align",
                    "insert",
                    "open",
                    "retreat",
                ):
                    pairs = env.data.contact.geom[: env.data.ncon]
                    if np.any(
                        (bolt_geoms[pairs[:, 0]] & fixture_geoms[pairs[:, 1]])
                        | (fixture_geoms[pairs[:, 0]] & bolt_geoms[pairs[:, 1]])
                    ):
                        fixture_contact_steps += 1
                        row.setdefault(
                            "first_bolt_fixture_contact",
                            {"step": env.step_count, "stage": stage},
                        )
                partner_contacts += int(
                    seen_nut and "nut" in touched and "bolt" in stage
                )
                for k, pos in initial.items():
                    movement[k] = max(
                        movement[k],
                        round(
                            float(np.linalg.norm(env.part_pose(k)[0] - pos) * 1000), 2
                        ),
                    )
                for goal in env.last_eval.goals:
                    if goal.met:
                        first_met.setdefault(goal.goal.part, env.step_count)
                        seen_nut |= goal.goal.part == "nut"
                limits.update(result.limits["speed_scaled"])
                if result.done:
                    break
            if result.done:
                break
            raw = result.obs
        goals = {
            g.goal.part: {
                "met": bool(g.met),
                "released": bool(g.released),
                "at_rest": bool(g.at_rest),
                "pose_ok": bool(g.pose_ok),
                "wrong_seat": g.wrong_seat,
                "distance_mm": round(1000 * g.distance, 2),
                "xyz_m": env.part_pose(g.goal.part)[0].round(5).tolist(),
                "rotation": env.part_pose(g.goal.part)[1].round(5).tolist(),
            }
            for g in env.last_eval.goals
        }
        for goal in env.task.goals:
            measures = env.goal_measures(goal) or []
            goals[goal.part]["measures"] = {
                m.label: {"error": m.err, "tolerance": m.tol} for m in measures
            }
        row.update(
            steps=env.step_count,
            success=result.success,
            score=result.score,
            goals=goals,
            first_met=first_met,
            bolt_fixture_steps=fixture_contact_steps,
            contacts=dict(contacts),
            partner_contacts=partner_contacts,
            max_part_motion_mm=dict(movement),
            clamps=dict(limits),
            safety=env.safety_peaks,
            stop=env.protective_stop,
            violations=env.last_eval.violations,
            actions=acthash.hexdigest(),
            act_s=round(elapsed, 4),
        )
        return row
    finally:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument(
        "route",
        choices=[
            "public",
            "bolt_first",
            "nut_first",
            "tray",
            "m36",
            "leaning_bolt",
            "leaning_nut",
            "crowded_bolt",
            "crowded_nut",
        ],
    )
    cli.add_argument("seed", type=int)
    cli.add_argument("room", choices=ROOMS)
    cli.add_argument("yaw", type=int)
    cli.add_argument("--frames", type=Path)
    args = cli.parse_args()
    sys.path.insert(0, os.environ["RC_ENGINE_DIR"])
    os.environ["RC_SAFETY_STOP"] = "measure"
    cv2.setNumThreads(1)
    print(json.dumps(run(**vars(args))))
