"""Run the frozen requested-order policy and its identity ablation on public practice starts."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from data_pipeline.sim import engine
from evaluation.challengers.fixture.benchmark import trial
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE, export as export_hybrid

FROZEN = "e1a8f4799ea4d225b2c0d2431930363ab1ef77aa"
FIXTURE = Path(__file__).resolve().parents[1]
ROOT = FIXTURE.parents[2]
DEV = (0, 1, 2, 3)
FRESH = tuple(range(64, 72))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, required=True)
    cli.add_argument("--variant", choices=["frozen", "clearance-only", "identity"], required=True)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--captures", type=Path)
    args = cli.parse_args()
    if not set(args.seeds).issubset(DEV + FRESH) or args.out.exists():
        cli.error("Use an unused output path and approved public comparison seeds")
    eng = engine.load()
    with TemporaryDirectory(prefix="fixture-identity-") as temp:
        code = export_hybrid(Path(temp) / "participant")
        package = code / "fixture"
        package.mkdir()
        (code / "manifest.json").write_text(json.dumps({
            "schema_version": 3, "contract": "v0", "entry_point": "fixture.policy:FixturePolicy"
        }) + "\n")
        for module in ("__init__", "policy", "nut", "bolt", "perception"):
            path = package / (module + ".py")
            path.write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show",
                f"{FROZEN}:evaluation/challengers/fixture/{path.name}"]))
        baseline_sources = {str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(code.rglob("*.py"))}
        if args.variant != "frozen":
            shutil.copyfile(FIXTURE/"bolt_identity.py", code/"fixture/bolt_identity.py")
            selected = "IdentityBoltSkill"
            if args.variant == "clearance-only":
                selected = "ClearanceOnly"
                with (code/"fixture/bolt_identity.py").open("a") as handle:
                    handle.write("\n\nclass ClearanceOnly(IdentityBoltSkill):\n"
                                 "    observe_part = BoltSkill.observe_part\n"
                                 "    act = BoltSkill.act\n")
            path = code/"fixture/policy.py"
            old = "from .bolt import BoltSkill"
            source = path.read_text()
            assert source.count(old) == 1
            path.write_text(source.replace(old, f"from .bolt_identity import {selected} as BoltSkill"))
        sources = {str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(code.rglob("*.py"))}
        sys.path.insert(0, str(code))
        os.environ["RC_WEIGHTS_DIR"] = str(DEFAULT_RELEASE/"weights")
        from fixture.policy import FixturePolicy
        class ReportingPolicy(FixturePolicy):
            def act(self, obs):
                before = self.active.stage if getattr(self,'active',None) is not None else None
                action = super().act(obs)
                active = self.active
                if active is not None and self.active_name == "smaller_bolt_to_hole":
                    if args.captures and (before != active.stage or obs['step'] % 12 == 0):
                        path=args.captures/str(seed)/f"{obs['step']:04d}-{active.stage}"
                        path.mkdir(parents=True,exist_ok=True)
                        for typ in ('images','goal'):
                            for role, payload in obs[typ].items():
                                if typ=='images' or (typ=='goal' and role in ('right','wrist')):
                                    (path/f'{typ}-{role}.jpg').write_bytes(base64.b64decode(payload))
                        (path/'pose.json').write_text(json.dumps(dict(proprio=obs['proprio'],
                            target=active.target.tolist() if active.target is not None else None,
                            heading=getattr(active,'heading',None),regrasped=active.regrasped,
                            evaluation_only={name: {k: v.tolist() for k,v in env.bolt_points(name).items()}
                                             for name in ('small_bolt','large_bolt')})))
                    if hasattr(active,"identity_log"):
                        self.identity_log = active.identity_log
                return action
        env=eng.TabletopEnv("bolt_and_nut_to_fixture")
        report=dict(variant=args.variant,task=env.task.task_id,team_revision=FROZEN,
                    engine=engine.provenance(eng),sources=sources,baseline_sources=baseline_sources,episodes=[])
        try:
            for seed in args.seeds:
                policy=ReportingPolicy()
                policy.load()
                row=trial(eng,env,policy,seed,1200)
                row['stage_trace']=[[s['step'],s['stage']] for s in row.pop('stages')]
                row['identity_log']=getattr(policy,'identity_log',[])
                report['episodes'].append(row)
                args.out.write_text(json.dumps(report,indent=2)+'\n')
                print(seed,row['success'],round(row['score'],4),row['final']['violations'],row['identity_log'],flush=True)
        finally:
            env.close()

if __name__=="__main__":
    main()
