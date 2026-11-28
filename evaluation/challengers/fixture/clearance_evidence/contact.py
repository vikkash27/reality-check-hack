"""Measure contact with the target nut after the bolt skill starts. Evaluator only."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_pipeline.sim import engine
from evaluation.challengers.fixture.benchmark import trial
from evaluation.challengers.fixture.export import export
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE


def intervals(values):
    groups = []
    for step in values:
        if groups and step == groups[-1][1] + 1:
            groups[-1][1] = step
        else:
            groups.append([step,step])
    return groups


def run(eng,env,policy):
    step = env.step
    nut_contacts, absent, checks = {}, [], 0
    def observe(action):
        nonlocal checks
        result = step(action)
        if policy.active_name != "smaller_bolt_to_hole":
            return result
        checks += 1
        goal = next(g for g in env.evaluate().goals if g.goal.part == "nut")
        if not goal.met:
            absent.append(env.step_count)
        bodies = set()
        for contact in env.data.contact[:env.data.ncon]:
            names = [env.model.body(env.model.geom_bodyid[i]).name for i in (contact.geom1,contact.geom2)]
            if "part_nut" in names:
                other = names[1-names.index("part_nut")]
                if other not in {"world","fixture"} and not other.startswith("part_"):
                    bodies.add(other)
        for body in bodies:
            nut_contacts.setdefault(body,[]).append(env.step_count)
        return result
    with patch.object(env,"step",observe):
        row = trial(eng,env,policy,71,1200)
    return dict(action_sha256=row["action_sha256"],initial_state_hash=row["initial_state_hash"],
                steps=row["steps"],score=row["score"],success=row["success"],final=row["final"],
                sampled_steps_after_handoff=checks,nut_goal_unmet_intervals=intervals(absent),
                robot_contact_intervals={b:intervals(ts) for b,ts in nut_contacts.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh path")
    with TemporaryDirectory() as tmp:
        code=export(Path(tmp)/"export")
        shutil.copy2(Path(__file__).resolve().parents[1]/"clearance.py",code/"fixture/clearance.py")
        sys.path.insert(0,str(code))
        os.environ["RC_WEIGHTS_DIR"]=str(DEFAULT_RELEASE/"weights")
        from fixture.policy import FixturePolicy
        from fixture.clearance import ClearanceBoltSkill
        from fixture import bolt
        eng=engine.load()
        env=eng.TabletopEnv("bolt_and_nut_to_fixture")
        try:
            baseline=FixturePolicy()
            baseline.load()
            x=run(eng,env,baseline)
            candidate=FixturePolicy()
            candidate.load()
            with patch.object(bolt,"BoltSkill",ClearanceBoltSkill):
                y=run(eng,env,candidate)
        finally:
            env.close()
    assert x["initial_state_hash"]==y["initial_state_hash"]
    args.out.write_text(json.dumps(dict(seed=71,frozen=x,clearance=y),indent=2)+"\n")

if __name__=="__main__":
    main()
