"""Blind two-scene transfer probe through the exported participant action schema."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.sim.engine import provenance
from evaluation.challengers.combined.export import export
from evaluation.challengers.constraints.scenes import make_world, suite
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE

ROOT=Path(__file__).resolve().parents[3]
ROLES=("wrist","left","right")
SEEDS=(60003,851204)


def run(policy, scene, ref):
    with make_world(scene, ROOT/".local/contestant-pack/engine") as w:
        w.reset()
        obs=w.observe()
        fingerprint=sha256(b"".join(obs[g][c].tobytes() for g in ("images","goal") for c in ROLES)).hexdigest()
        assert fingerprint==ref["observation_sha256"], "Starting frames differ from constraint controller"
        goal=w.eng.schema.encode_policy_images(obs["goal"],90)
        target0=w.target.copy()
        q0=np.array(obs["proprio"]["joint_pos"])
        max_target=max_joint=max_delta=0.
        grippers=set()
        digest=sha256()
        calls=moving=0
        score360=None
        while not w.score()["done"]:
            if w.steps:obs=w.observe()
            wire=dict(episode_id="opaque-episode",step=w.steps,schema_version=3,instruction=obs["instruction"],
                      images=w.eng.schema.encode_policy_images(obs["images"],90),goal=goal,proprio=obs["proprio"])
            response=policy.act(wire)
            digest.update(json.dumps(response,sort_keys=True,separators=(",",":")).encode())
            calls+=1
            for a in w.eng.schema.parse_action(response):
                delta=float(np.max(np.abs(a.values)))
                max_delta=max(max_delta,delta)
                moving+=int(delta>0)
                grippers.add(a.gripper)
                score=w.step([*a.values,a.gripper])
                max_target=max(max_target,float(np.max(np.abs(w.target-target0))))
                max_joint=max(max_joint,float(np.max(np.abs(w.data.qpos[:6]-q0))))
                if w.steps==360:score360=score
                if score["done"]:break
        return dict(case=scene.case_id,instruction=obs["instruction"],fingerprint=fingerprint,
                    score_at_matched_horizon_360=score360,terminal=w.score(),calls=calls,arm_rows_with_motion=moving,
                    max_abs_command_delta_rad=max_delta,max_abs_target_change_rad=max_target,
                    max_abs_measured_joint_drift_rad=max_joint,distinct_commanded_gripper=sorted(grippers),
                    action_sha256=digest.hexdigest(),
                    applied_rows=len(w.applied_rows),
                    applied_rows_sha256=sha256(np.asarray(w.applied_rows, dtype="<f8").tobytes()).hexdigest(),
                    diagnostics=policy.diagnostics(),
                    constraint_control=dict(score=ref["score"],fingerprint=ref["observation_sha256"])),provenance(w.eng)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    if args.out.exists():parser.error("choose a fresh output file")
    refs=json.loads((ROOT/"evaluation/challengers/constraints/evidence/native-pairs.json").read_text())["rows"]
    with TemporaryDirectory() as tmp:
        code=export(Path(tmp)/"candidate")
        sys.path.insert(0,str(code))
        os.environ["RC_WEIGHTS_DIR"]=str(DEFAULT_RELEASE/"weights")
        from combined.policy import CombinedPolicy
        report=dict(seeds=SEEDS,roles=ROLES,jpeg_quality=90,participant_fields=["episode_id","step","schema_version","instruction","images","goal","proprio"],
                    code_sha256={str(p.relative_to(code)):sha256(p.read_bytes()).hexdigest() for p in sorted(code.rglob("*.py"))},episodes=[])
        for s in SEEDS:
            case=next(c for c in suite() if c.seed==s)
            ref=next(r for r in refs if r["case"]["seed"]==s and r["mode"]=="constraints")
            policy=CombinedPolicy();policy.load()
            row,report["engine"]=run(policy,case,ref)
            report["episodes"].append(row)
            args.out.write_text(json.dumps(report,indent=2)+"\n")
            print(case.case_id,row["terminal"],row["arm_rows_with_motion"],flush=True)
if __name__=="__main__":
    main()
