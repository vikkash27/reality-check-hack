"""Score a candidate in its own native public engine. Oracle measurements below are diagnostics only."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from data_pipeline.sim import engine
from data_pipeline.sim.playground import load_policy
from evaluation.kazy_release import CODE, MODEL

ROOT = Path(__file__).resolve().parents[3]


def trial(eng, env, seed, policy, cap, diagnose=False):
    env.configure_episode("three_view", cap, None)
    env.render = True
    obs = env.reset(seed, options={"profile":"public"})
    stages = []
    seconds = 0.
    scaled = 0
    action_digest = hashlib.sha256()
    start = time.monotonic()
    while True:
        before = env.step_count
        packet = dict(eng.schema.encode_obs(env.spec, before, obs, 90), episode_id=f"native-{seed}")
        begin = time.monotonic()
        action = policy.act(packet)
        seconds += time.monotonic() - begin
        action_digest.update(json.dumps(action, sort_keys=True, separators=(",", ":")).encode())
        stage = getattr(policy, "stage", "?")
        if diagnose and (not stages or stages[-1]["stage"] != stage):
            state = env.render_pose()
            centres = {b:[round(v,4) for v in state["bodies"][b][:3]] for b in state["parts"]}
            stages.append(dict(step=before, stage=stage, parts=centres, palm=packet["proprio"]["ee_pos"],
                               target=getattr(policy,"target",None), grip=packet["proprio"]["gripper"]))
        actions = eng.schema.parse_action(action)
        for i, a in enumerate(actions):
            env.render = i == len(actions)-1
            result = env.step(a)
            scaled += sum(result.limits["speed_scaled"].values())
            if result.done: break
        if result.done: break
        obs = result.obs
    row = dict(seed=seed, instruction=packet["instruction"], steps=env.step_count, success=bool(result.success),
               action_sha256=action_digest.hexdigest(), score=float(result.score), quality=float(result.quality), clamp_counts=scaled,
               policy_s=round(seconds,4),wall_s=round(time.monotonic()-start,3))
    if diagnose: row["stages"] = stages
    return row


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",required=True)
    cli.add_argument("--baseline",action="store_true")
    cli.add_argument("--diagnose",action="store_true")
    cli.add_argument("--cap",type=int,default=420)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    eng=engine.load()
    env=eng.TabletopEnv("bolt_to_tray")
    out=dict(engine=engine.provenance(eng), code=CODE, weights=MODEL, cap=args.cap, baseline=args.baseline,
             challenger_sha256=None if args.baseline else hashlib.sha256(Path(__file__).with_name("washer.py").read_bytes()).hexdigest(), episodes=[])
    try:
        for seed in args.seeds:
            policy=load_policy(ROOT/".local/releases/kazy"/f"{CODE}-{MODEL}")
            if not args.baseline:
                from .washer import WasherTray
                policy=WasherTray();policy.load()
            result=trial(eng,env,seed,policy,args.cap,args.diagnose)
            out["episodes"].append(result)
            args.out.write_text(json.dumps(out,indent=2,default=lambda a:a.tolist())+"\n")
            print({k:v for k,v in result.items() if k!="stages"},flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
