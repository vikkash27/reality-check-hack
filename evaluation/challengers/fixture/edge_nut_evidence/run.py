"""Evaluate the edge-standing nut recovery on official public seeds in native CPU MuJoCo.

Development-only. The skill under test sees only the encoded wire packet. This evaluator reads
simulator truth to log the nut orientation before and after recovery, decoy and small-bolt
displacement and arm contact with the decoy, and (with --oracle) to supply a privileged prior for an
upper-bound run. Run with the engine interpreter and an OpenCV site-packages on the path:

    PYTHONPATH=.:evaluation/challengers/vision_ik:<cv2 site-packages> \
      ~/Downloads/reality-check-practice/engine/.venv/bin/python \
      -m evaluation.challengers.fixture.edge_nut_evidence.run --seeds 1 2 --strategy nudge --out /tmp/x.json
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fixture import edge_nut
from kinematics import HOME

TASK = "bolt_and_nut_to_fixture"


def nut_state(env):
    p, r = env.part_pose("nut")
    tilt = math.degrees(math.acos(min(1., abs(r[2, 2]))))  # axis from vertical: 0 lying, 90 on edge
    pose = "lying" if tilt < 15 else "on_edge" if tilt > 75 else "tilted"
    return {"xyz": np.round(p, 4).tolist(), "axis_tilt_deg": round(tilt, 2), "pose": pose}


def truth_prior(env):
    p, r = env.part_pose("nut")
    return {"xy": p[:2].copy(), "yaw": math.atan2(r[1, 2], r[0, 2]), "pose": "on_edge", "source": "wrist"}


def arm_bodies(env, mj):
    m = env.model
    root = next(i for i in range(m.nbody) if "shoulder" in (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, i) or ""))
    out = set()
    for b in range(m.nbody):
        a = b
        while a > 0 and a != root:
            a = m.body_parentid[a]
        if a == root:
            out.add(b)
    return out


def touching(env, arm, body):
    m, d = env.model, env.data
    for c in d.contact[:d.ncon]:
        pair = {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]}
        if body in pair and pair & arm:
            return True
    return False


def trial(eng, env, seed, args):
    env.configure_episode("three_view", args.cap, None)
    env.render = True
    raw = env.reset(seed, options={"profile": "public"})
    initial = nut_state(env)
    if initial["pose"] != "on_edge" and not args.all:
        return {"seed": seed, "skipped": "nut not on edge", "initial": initial}
    decoy0, bolt0 = env.part_pose("large_bolt")[0], env.part_pose("small_bolt")[0]
    arm = arm_bodies(env, eng.mujoco)
    decoy_body, bolt_body = env.part_body["large_bolt"], env.part_body["small_bolt"]
    hook = (lambda obs: truth_prior(env)) if args.oracle else None
    skill = edge_nut.EdgeAwareNutSkill(None if args.strategy == "nut_only" else args.strategy, prior_hook=hook)
    step, seconds, digest, events, prev = 0, 0., hashlib.sha256(), [], None
    decoy_contacts = bolt_contacts = 0
    decoy_stages = {}
    first_met = after = before = None
    phase = "nut"
    while True:
        obs = dict(eng.schema.encode_obs(env.spec, step, raw, 90), episode_id=f"edge-{seed}")
        begin = time.perf_counter()
        if step == 0:
            skill.reset(obs, HOME)
        pkt = skill.act(obs)
        seconds += time.perf_counter() - begin
        digest.update(json.dumps(pkt, sort_keys=True).encode())
        if skill.phase != phase:
            if skill.phase == "recover":
                before = nut_state(env)
            else:
                after = nut_state(env)
            phase = skill.phase
        if skill.stage != prev:
            events.append({"step": step, "stage": skill.stage, "reason": skill.reason, "nut": nut_state(env)})
            prev = skill.stage
        for i, action in enumerate(eng.schema.parse_action(pkt)):
            env.render = i + 1 == len(pkt["actions"])
            result = env.step(action)
            if touching(env, arm, decoy_body):
                decoy_contacts += 1
                decoy_stages[skill.stage] = decoy_stages.get(skill.stage, 0) + 1
            bolt_contacts += touching(env, arm, bolt_body)
            if result.done:
                break
        step = env.step_count
        goal = next(g for g in env.evaluate().goals if g.goal.part == "nut")
        if goal.met and first_met is None:
            first_met = step
        if result.done or (args.stop_on_end and (skill.done or skill.failed)):
            break
        raw = result.obs
    ev = env.evaluate()
    rec = skill.recovery
    nut_goal = next(g for g in ev.goals if g.goal.part == "nut")
    return {
        "seed": seed, "strategy": args.strategy, "oracle": args.oracle, "initial": initial,
        "nut_before_recovery": before, "nut_after_recovery": after, "final_nut": nut_state(env),
        "recovery": None if rec is None else {"done": rec.done, "failed": rec.failed, "reason": rec.reason,
                                               "attempts": rec.attempt, "log": rec.log,
                                               "nut_xy": None if rec.nut_xy is None else rec.nut_xy.round(4).tolist()},
        "handover": skill.handover, "skill_done": skill.done, "skill_failed": skill.failed, "reason": skill.reason,
        "nut_goal": {"met": bool(nut_goal.met), "pose_ok": bool(nut_goal.pose_ok), "distance_m": round(nut_goal.distance, 4),
                     "quality": round(nut_goal.quality, 4)},
        "first_nut_met_step": first_met, "steps": env.step_count,
        "episode_done": bool(result.done), "score": float(result.score), "success": bool(result.success),
        "violations": ev.violations,
        "decoy_moved_mm": round(1000 * float(np.linalg.norm(env.part_pose("large_bolt")[0] - decoy0)), 2),
        "small_bolt_moved_mm": round(1000 * float(np.linalg.norm(env.part_pose("small_bolt")[0] - bolt0)), 2),
        "arm_decoy_contact_steps": int(decoy_contacts), "decoy_contact_stages": decoy_stages, "arm_small_bolt_contact_steps": int(bolt_contacts),
        "policy_s": round(seconds, 3), "action_sha256": digest.hexdigest(), "events": events,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", required=True)
    cli.add_argument("--strategy", choices=["nudge", "regrasp", "nut_only"], default="nudge")
    cli.add_argument("--oracle", action="store_true", help="privileged prior: evaluator upper bound only")
    cli.add_argument("--fresh", action="store_true", help="new engine env per seed")
    cli.add_argument("--all", action="store_true", help="also run seeds whose nut lies flat")
    cli.add_argument("--stop-on-end", action="store_true", help="stop when the nut skill ends, skip scoring")
    cli.add_argument("--cap", type=int, default=1200)
    cli.add_argument("--engine-dir", type=Path, default=Path(".local/contestant-pack/engine"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("choose a new output path")
    eng = engine.load(args.engine_dir)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(Path(edge_nut.__file__).parent.glob("*.py"))}
    report = {"task": TASK, "profile": "public", "strategy": args.strategy, "oracle": args.oracle,
              "fresh": args.fresh, "cap": args.cap, "engine": engine.provenance(eng), "sources": sources,
              "episodes": []}
    env = None
    for seed in args.seeds:
        if env is None or args.fresh:
            if env is not None:
                env.close()
            env = eng.TabletopEnv(TASK)
        row = trial(eng, env, seed, args)
        report["episodes"].append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1, default=float) + "\n")
        print(seed, {k: row.get(k) for k in ("skipped", "reason", "score", "first_nut_met_step", "decoy_moved_mm",
                                            "arm_decoy_contact_steps")},
              "after", row.get("nut_after_recovery"), flush=True)
    env.close()


if __name__ == "__main__":
    main()
