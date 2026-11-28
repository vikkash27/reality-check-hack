"""Native MuJoCo development test with simulator diagnostics kept outside Policy.act."""
import argparse
import base64
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter

import mujoco
from PIL import Image, ImageDraw
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from pure_policy import PurePolicy, VIEWS


def development(washer_report):
    washer = json.loads(washer_report.read_text())["teacher"]["case"]
    parts = [("nut", "nut_m30", [.85, -.115], 14),
             ("bolt", "bolt_m24x70", [.69, -.26], -25),
             ("washer", "washer_m33", [.570, -.38], 0)]
    spec = dict(task_id="local_named_nut_development", kind="tabletop", visibility="public",
                instructions=["Seat the M30 nut in its matching hex pocket."],
                parts=[dict(id=name, part=kind, spawn=dict(xy=xy, jitter=[.006, .006],
                                                          yaw_deg=yaw, yaw_jitter_deg=8, pose="lying"))
                       for name, kind, xy, yaw in parts],
                goals=[dict(part="nut", seat="hex_m30")],
                decoys=[dict(part=name, not_in=["tray", "hex_m30", "bore_m24", "bore_m16"])
                        for name in ("bolt", "washer")])
    return {"washer": dict(washer, requested="part"),
            "mixed": dict(seed=7738911, room="office", spec=spec, requested="nut"),
            "tray": dict(seed=918164, room="office", spec="bolt_to_tray", requested="bolt"),
            "fixture": dict(seed=918166, room="workshop", spec="bolt_and_nut_to_fixture", requested="nut")}


def observation(env):
    env.render = True
    wire = schema.encode_obs(env.spec, env.step_count, env._obs(), 90)
    env.render = False
    wire["episode_id"] = "pure-development"
    return wire


def frame(wire):
    image = Image.new("RGB", (600, 246), "white")
    ImageDraw.Draw(image).text((4, 3), f"Step {wire['step']} | current above, goal below | wrist / left / right", fill="black")
    for row, key in enumerate(("images", "goal")):
        for col, view in enumerate(VIEWS):
            with Image.open(BytesIO(base64.b64decode(wire[key][view]))) as tile:
                image.paste(tile.resize((200, 112)), (col * 200, row * 112 + 20))
    return image


def contact_geoms(env):
    def name(geom):
        return mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or f"geom_{geom}"

    return sorted({tuple(sorted((name(int(contact.geom1)), name(int(contact.geom2)))))
                   for contact in env.data.contact[:env.data.ncon]})


def run(policy, checkpoint, case, path):
    settings = case["spec"]
    env = TabletopEnv(settings if isinstance(settings, str) else TableTask.from_pack(settings))
    start_clock = perf_counter()
    frames, commands, trace, touched_at = [], [], [], {}
    limits, violations = Counter(), set()
    spent = max_lift = 0.
    goal_part = case["requested"]
    try:
        env.configure_episode("three_view", 1200, None)
        env.reset(case["seed"], options={"profile": "public", "room": case["room"]})
        reset = env.state_hash()
        wire = observation(env)
        reset_wire = sha256(json.dumps(wire, sort_keys=True).encode()).hexdigest()
        start = env.part_pose(goal_part)[0].copy()
        result = None
        while spent < 60:
            if env.step_count % 24 == 0:
                frames.append(frame(wire))
            now = perf_counter()
            packet = policy.act(wire)
            spent += perf_counter() - now
            if spent >= 60:
                break
            commands.append({"step": env.step_count, "response": packet})
            for action in schema.parse_action(packet):
                result = env.step(action)
                limits.update(result.limits["speed_scaled"])
                pose = env.part_pose(goal_part)[0]
                max_lift = max(max_lift, float(pose[2] - start[2]))
                parts = env._contact_parts()
                for name in parts:
                    touched_at.setdefault(name, env.step_count)
                violations.update(env.last_eval.violations)
                trace.append(dict(step=env.step_count, ee_xyz=env.data.site_xpos[env.tip].tolist(),
                                  target_xyz=pose.tolist(), contact=sorted(parts),
                                  peaks=dict(env.safety_peaks)))
                if result.done:
                    break
            wire = observation(env)
            if result.done:
                break
        frames.append(frame(wire))
        path.mkdir(parents=True, exist_ok=True)
        frames[0].save(path / "six-views.gif", save_all=True, append_images=frames[1:], duration=180, loop=0)
        (path / "trace.json").write_text(json.dumps(dict(commands=commands, trace=trace), separators=(",", ":")) + "\n")
        evaluation = env.last_eval
        summary = dict(case=case, checkpoint_sha256=checkpoint, initial_hash=reset,
                       initial_observation_sha256=reset_wire, terminal_hash=env.state_hash(),
                       result=bool(result and result.success), score=float(result.score) if result else 0.,
                       stop=env.protective_stop, safety_peaks=env.safety_peaks, limits=dict(limits),
                       contact_geoms_at_stop=contact_geoms(env) if env.protective_stop else [],
                       first_requested_contact=touched_at.get(goal_part), first_contact=touched_at,
                       max_target_lift_mm=max_lift * 1000, violations=sorted(violations),
                       goals=[dict(met=g.met, released=g.released, at_rest=g.at_rest, pose_ok=g.pose_ok)
                              for g in evaluation.goals], steps=env.step_count, act_s=spent,
                       end_reason=("protective_stop" if env.protective_stop else "settled"
                                   if result and result.success else "act_budget_exceeded"
                                   if spent >= 60 else "step_limit"), elapsed_s=perf_counter()-start_clock)
        (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "case"}), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("washer_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("layout", choices=("washer", "mixed", "tray", "fixture"))
    args = parser.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Organiser protective stops must be enabled")
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    policy = PurePolicy()
    policy.load()
    checkpoint = sha256((args.weights / "policy.npz").read_bytes()).hexdigest()
    run(policy, checkpoint, development(args.washer_report)[args.layout], args.output / args.layout)


if __name__ == "__main__":
    main()
