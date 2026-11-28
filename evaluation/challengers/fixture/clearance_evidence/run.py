"""Run matched full episodes from staged immutable control code; scorer data stays here."""
import argparse
import hashlib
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

ROOT = Path(__file__).resolve().parents[4]
SEEDS = (0, 1, 2, 3, 64, 65, 66, 67, 68, 69, 70, 71)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed71",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output path")
    folder=ROOT/"evaluation/challengers/fixture"
    control = {}
    for tag in ("full-v3-requested","full-v3-fresh"):
        r=json.loads((folder/"evidence"/(tag+".json")).read_text())
        control.update({e["seed"]:e for e in r["episodes"]})
    with TemporaryDirectory(prefix="rc-clearance-") as temp:
        code=export(Path(temp)/"code")
        for name,pathhash in r["sources"].items():
            dest=code/name
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=pathhash:
                raise ValueError(f"Frozen control module mismatch {name}")
        shutil.copy2(folder/"clearance.py",code/"fixture/clearance.py")
        sys.path.insert(0,str(code))
        os.environ["RC_WEIGHTS_DIR"]=str(DEFAULT_RELEASE/"weights")
        from fixture.policy import FixturePolicy
        from fixture.clearance import ClearanceBoltSkill
        from fixture import bolt
        class Candidate(FixturePolicy):
            def load(self):
                super().load()
                self.laydowns = []

            def act(self, obs):
                response = super().act(obs)
                skill = self.active
                if isinstance(skill, ClearanceBoltSkill) and skill.offset is not None and not self.laydowns:
                    self.laydowns.append(dict(step=obs["step"], part_xy=skill.target.tolist(),
                                              offset_m=skill.offset.tolist(), heading=skill.heading,
                                              protected_pocket=skill.pocket.tolist(), bore=skill.hole.tolist()))
                return response

            def _activate(self,obs):
                after_nut = any(x["skill"]=="nut_to_pocket" and x["done"] for x in self.finished)
                with patch.object(bolt,"BoltSkill",lambda: ClearanceBoltSkill(after_nut)):
                    super()._activate(obs)
        eng=engine.load()
        env=eng.TabletopEnv("bolt_and_nut_to_fixture")
        out=dict(ordered_seeds=SEEDS,control_code_sha256={k:v for k,v in r["sources"].items() if (code/k).exists()},
                 candidate_sha256=hashlib.sha256((folder/"clearance.py").read_bytes()).hexdigest(),
                 engine=engine.provenance(eng),episodes=[])
        try:
            for seed in ((71,) if args.seed71 else SEEDS):
                policy=Candidate()
                policy.load()
                row=trial(eng,env,policy,seed,1200)
                row["clearance_decisions"]=policy.laydowns
                before=control[seed]
                assert row["initial_state_hash"]==before["initial_state_hash"]
                row["control"]={k:before[k] for k in ("action_sha256","initial_state_hash","score","success","steps","final")}
                row["action_hash_matches_control"]=row["action_sha256"]==before["action_sha256"]
                print(seed,round(before["score"],2),round(row["score"],2),row["success"],row["first_met_at_chunk_end"],row["action_hash_matches_control"],flush=True)
                out["episodes"].append(row)
                args.out.write_text(json.dumps(out,indent=2)+"\n")
        finally:
            env.close()

if __name__=="__main__":
    main()
