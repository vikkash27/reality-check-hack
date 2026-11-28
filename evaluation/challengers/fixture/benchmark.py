"""Run an offline candidate against full official episodes and inspect each goal."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory

from data_pipeline.sim import engine
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE
from evaluation.challengers.hybrid.journal import NativeJournal
from .export import export


def observe_goals(env):
    evaluation = env.evaluate()
    goals = {g.goal.part: dict(met=bool(g.met), pose_ok=bool(g.pose_ok), released=bool(g.released),
                              at_rest=bool(g.at_rest), wrong_seat=g.wrong_seat, distance_m=round(g.distance,5),
                              quality=round(g.quality,4)) for g in evaluation.goals}
    return dict(goals=goals, violations=evaluation.violations)


def trial(eng, env, policy, seed, cap, journal=None):
    env.configure_episode("three_view",cap,None)
    env.render = True
    observation = env.reset(seed, options={"profile":"public"})
    initial_hash = env.state_hash()
    seconds = 0.
    stages = []
    first_met = {}
    action_hash = hashlib.sha256()
    while True:
        step = env.step_count
        packet = dict(eng.schema.encode_obs(env.spec,step,observation,90), episode_id=f"fixture-{seed}")
        begin = time.perf_counter()
        if journal is None:
            raw = policy.act(packet)
            seconds += time.perf_counter() - begin
        else:
            raw = journal.act(packet)
            seconds += journal.pending["act_ms"]["total"] / 1000
        action_hash.update(json.dumps(raw,sort_keys=True,separators=(",",":")).encode())
        diag = policy.diagnostics()
        if not stages or stages[-1]["stage"] != diag["stage"]:
            stages.append(dict(step=step, stage=diag["stage"], **observe_goals(env)))
        actions = eng.schema.parse_action(raw)
        for i, action in enumerate(actions):
            env.render = i+1==len(actions)
            result = env.step(action)
            if result.done: break
        for goal in env.evaluate().goals:
            if goal.met:
                first_met.setdefault(goal.goal.part,env.step_count)
        if result.done: break
        observation = result.obs
    return dict(seed=seed, instruction=packet["instruction"], steps=env.step_count,
                success=bool(result.success), score=float(result.score), quality=float(result.quality),
                policy_s=round(seconds,4), action_sha256=action_hash.hexdigest(), initial_state_hash=initial_hash,
                first_met_at_chunk_end=first_met, final=observe_goals(env), stages=stages)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,nargs="+",required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--skill",choices=["smaller_bolt_to_hole","nut_to_pocket"])
    selection = cli.add_mutually_exclusive_group()
    selection.add_argument("--combined",action="store_true",help="Test generalized goals and improved tray handling")
    cli.add_argument("--washer-release",action="store_true",help="Enable the washer release challenger within --combined")
    selection.add_argument("--guarded",action="store_true",help="Test the geometry-aware regrasp challenger")
    selection.add_argument("--baseline",action="store_true",help="Run the frozen hybrid in the same engine and renderer")
    cli.add_argument("--order",choices=["instruction","nut-first","bolt-first"],default="instruction")
    cli.add_argument("--task",choices=["bolt_to_tray","bolt_and_nut_to_fixture"],default="bolt_and_nut_to_fixture")
    cli.add_argument("--cap",type=int,default=1200)
    cli.add_argument("--journal-dir",type=Path,help="Save camera, proprio and action journals for Rerun")
    args = cli.parse_args()
    if args.washer_release and not args.combined:
        cli.error("--washer-release requires --combined")
    if args.out.exists(): cli.error("Choose a new output path")
    eng = engine.load()
    with TemporaryDirectory(prefix="fixture-eval-") as tmp:
        if args.combined:
            from evaluation.challengers.combined.export import export as export_combined
            code = export_combined(Path(tmp) / "source", washer_release=args.washer_release)
        else:
            code = export(Path(tmp) / "source", guarded=args.guarded)
        sys.path.insert(0,str(code))
        os.environ["RC_WEIGHTS_DIR"] = str(DEFAULT_RELEASE / "weights")
        from fixture.policy import FixturePolicy
        if args.baseline:
            if args.guarded or args.skill or args.order != "instruction":
                cli.error("The baseline uses its original router")
            from hybrid.policy import HybridPolicy
            policy = HybridPolicy()
        elif args.combined:
            from combined.policy import CombinedPolicy
            policy = CombinedPolicy(args.skill, args.order)
        elif args.guarded:
            from fixture.guarded import GuardedFixturePolicy
            policy = GuardedFixturePolicy(args.skill, args.order)
        else:
            policy = FixturePolicy(args.skill, args.order)
        policy.load()
        env = eng.TabletopEnv(args.task)
        report = dict(task=args.task,combined=args.combined,washer_release=args.washer_release,guarded=args.guarded,baseline=args.baseline,skill=args.skill,order=args.order,max_steps=args.cap,engine=engine.provenance(eng),
                      sources={str(p.relative_to(code)):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(code.rglob("*.py"))},episodes=[])
        if args.journal_dir:
            args.journal_dir.mkdir(parents=True,exist_ok=False)
        try:
            for seed in args.seeds:
                path = args.journal_dir / f"episode-{seed}.jsonl" if args.journal_dir else None
                with (path.open("x") if path else nullcontext()) as stream:
                    journal = NativeJournal(stream,policy,args.task,seed) if stream else None
                    row = trial(eng,env,policy,seed,args.cap,journal)
                    if journal:
                        journal.finish(row)
                if path:
                    with path.open("rb") as recorded:
                        row["journal_sha256"] = hashlib.file_digest(recorded,"sha256").hexdigest()
                report["episodes"].append(row)
                args.out.parent.mkdir(parents=True,exist_ok=True)
                tmpout = args.out.with_suffix(".tmp")
                tmpout.write_text(json.dumps(report,indent=2)+"\n")
                tmpout.replace(args.out)
                print(seed, row["success"],row["score"],row["first_met_at_chunk_end"],flush=True)
        finally:
            env.close()


if __name__ == "__main__": main()
