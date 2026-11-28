"""Pair the published controller and an observation-only retry on matched development scenes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from data_pipeline.sim import engine
from data_pipeline.sim.playground import force_open
from evaluation.kazy_release import CODE, MODEL, prepare

ROOT = Path(__file__).resolve().parents[3]
TASK = "bolt_to_tray"


def run(eng, env, policy, seed, fault, cap):
    manager = eng.EpisodeManager({TASK: env}, 90)
    policy.load()
    frame = manager.reset(dict(task_id=TASK, seed=seed, max_steps=cap,
                               options={"profile": "public"}, camera_configuration="three_view"))
    stage_start = {}
    phases = []
    initial = frame["simulator_state"]["target"]
    first = hashlib.sha256(frame["observation"]["images"]["right"].encode()).hexdigest()
    fault_steps = 0
    while not frame["done"]:
        obs = dict(frame["observation"], episode_id=frame["episode_id"])
        stage = getattr(policy, "stage", "detect")
        if not phases or phases[-1][0] != stage:
            phases.append((stage, frame["step"]))
        stage_start.setdefault(stage, frame["step"])
        retried = getattr(policy, "retries", 0) > 0
        response = policy.act(obs)
        sent = []
        for offset, action in enumerate(response.get("actions", [response])):
            replace = fault == "missed_grasp" and force_open(fault, stage, frame["step"] + offset - stage_start[stage], retried)
            if replace and action["gripper"] != 1.:
                fault_steps += 1
                action = dict(action, gripper=1.)
            sent.append(action)
        frame = manager.step(dict(episode_id=frame["episode_id"], step=frame["step"],
                                  action=dict(type="action_chunk", actions=sent, chunk_len=len(sent))))
    return dict(seed=seed, fault=fault, success=frame["success"], score=frame["score"], steps=frame["step"],
                quality=frame["quality"], injected_steps=fault_steps, stages=phases,
                initial_view_digest=first, initial_target=initial, final_hash=frame["info"]["state_hash"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--max-steps", type=int, default=420)
    parser.add_argument("--engine-dir", default=ROOT / ".local/contestant-pack/engine")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    release = prepare(ROOT / ".local/releases/kazy")
    # Materialize the exact committed source, independently of caches or checkout edits.
    source = args.output / "code"
    source.mkdir()
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(subprocess.check_output(
            ["git", "-C", release / "code", "archive", CODE]))) as archive:
        archive.extractall(source, filter="data")
    os.environ["RC_WEIGHTS_DIR"] = str(release / "weights")
    sys.path[:0] = [str(source), str(ROOT / "rc_sdk")]
    from challenger import VisionIK
    from evaluation.challengers.grasp_retry.grasp_check import GraspCheckedVisionIK
    eng = engine.load(args.engine_dir)
    env = eng.TabletopEnv(TASK)
    report = dict(base=CODE, weights=MODEL, candidate_sha256=hashlib.sha256(
        Path(__file__).with_name("grasp_check.py").read_bytes()).hexdigest(),
        pack_revision=(eng.dir.parent / "PUBLISHED_FROM").read_text().strip(),
        max_steps=args.max_steps, matched=[], simulator="native MuJoCo development, engine-v2")
    try:
        for seed in args.seeds:
            for fault in ("clean", "missed_grasp"):
                before = run(eng, env, VisionIK(), seed, fault, args.max_steps)
                after = run(eng, env, GraspCheckedVisionIK(), seed, fault, args.max_steps)
                if before["initial_view_digest"] != after["initial_view_digest"] or before["initial_target"] != after["initial_target"]:
                    raise ValueError("Mismatched initial states")
                report["matched"].append(dict(baseline=before, challenger=after))
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(seed, fault, before["success"], after["success"], before["score"], after["score"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
