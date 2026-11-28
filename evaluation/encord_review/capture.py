"""Capture exactly the JPEG observations seen by the frozen native fixture benchmark."""
import argparse
import base64
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from data_pipeline.sim import engine
from evaluation.challengers.fixture.benchmark import trial

ROLES = ("wrist", "left", "right")
LEGACY_BLOBS = {
    "fixture/held_bolt.py": "c411cd673ac61a82ef3bb1a12a606bc626262493",
    "fixture/policy.py": "81220d3276fcc6da87b9777aac823d17ba7aef11",
}


def stage_source(staged, cohort, hashes, destination):
    for rel, digest in hashes.items():
        blob = (staged / rel).read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest and cohort == "requested" and rel in LEGACY_BLOBS:
            blob = subprocess.check_output(["git", "cat-file", "blob", LEGACY_BLOBS[rel]])
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Frozen policy source differs: {rel}")
        out = destination / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)


class Capture:
    def __init__(self, policy, path):
        self.policy = policy
        self.path = path
        self.packets = []

    def act(self, packet):
        step = packet["step"]
        row = {"step": step, "files": {}}
        for role in ROLES:
            name = f"{step:04d}-{role}.jpg"
            (self.path / name).write_bytes(base64.b64decode(packet["images"][role], validate=True))
            row["files"][role] = name
        action = self.policy.act(packet)
        row["stage"] = self.policy.diagnostics()["stage"]
        self.packets.append(row)
        return action

    def diagnostics(self):
        return self.policy.diagnostics()


def trace_steps(env, output):
    """Evaluation-only observer. This code runs after physics advances, outside policy.act."""
    step = env.step
    fields = ["step", "nut_met", "nut_distance_m", "small_bolt_met", "violations",
              "small_bolt_z", "large_bolt_z", "nut_z"]
    writer = csv.DictWriter(output, fields)
    writer.writeheader()

    def logged(action):
        result = step(action)
        ev = env.evaluate()
        goals = {goal.goal.part: goal for goal in ev.goals}
        writer.writerow(dict(step=env.step_count, nut_met=int(goals["nut"].met),
                             nut_distance_m=goals["nut"].distance, small_bolt_met=int(goals["small_bolt"].met),
                             violations=";".join(ev.violations),
                             **{k+"_z":env.part_pose(k)[0][2] for k in ("small_bolt", "large_bolt", "nut")}))
        return result

    env.step = logged


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=[2,3,69,71], required=True)
    p.add_argument("--staged", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scorer-only", action="store_true", help="Save post-step scorer CSV instead of JPEGs")
    args = p.parse_args()
    cohort = "requested" if args.seed < 64 else "fresh"
    filename = f"full-v3-{cohort}.json"
    archive = Path(__file__).resolve().parents[1] / "challengers/fixture/evidence" / filename
    src = json.loads(archive.read_text())
    expected = next(ep for ep in src["episodes"] if ep["seed"] == args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    eng = engine.load()
    with TemporaryDirectory() as temp:
        stage_source(args.staged, cohort, src["sources"], Path(temp))
        sys.path.insert(0, temp)
        from fixture.policy import FixturePolicy
        env = eng.TabletopEnv(src["task"])
        policy = FixturePolicy()
        policy.load()
        capture = Capture(policy, args.output)
        try:
            if args.scorer_only:
                with (args.output / "score.csv").open("w", newline="") as stream:
                    trace_steps(env, stream)
                    result = trial(eng, env, policy, args.seed, src["max_steps"])
            else:
                result = trial(eng, env, capture, args.seed, src["max_steps"])
        finally:
            env.close()
        match = {key: result[key] == expected[key] for key in
                 ("initial_state_hash", "action_sha256", "instruction", "final", "steps", "score", "success")}
        record = dict(archive=filename, archived_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                      match=match, result=result, packets=capture.packets, runtime=engine.provenance(eng),
                      source_sha256=src["sources"], seed=args.seed)
        (args.output / "capture.json").write_text(json.dumps(record,indent=2)+"\n")
        if not all(match.values()):
            raise ValueError(f"Frozen benchmark reproduction mismatch: {match}")
        print(args.seed, result["score"], match, flush=True)


if __name__ == "__main__":
    main()
