"""Paired nut-to-tray rollouts: no-refit learned waypoints, classical fastener policy, swapped goal."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.sim import engine
from data_pipeline.sim.seeds import check_seed
from evaluation.challengers.fastener_goals.benchmark import ROOMS, episode
from evaluation.challengers.fastener_goals.export import export
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE

TASK = "lab_nut_sort"
# Declared before any rollout: new layouts outside every earlier fastener block.
BLOCKS = {"new": (47200, 47210)}
WEIGHTS_SHA256 = "aac03af4f5395ec4dc18a835a260c29a5aecbcaf65f9c363e6110c0cac19b744"
MODES = ("waypoint", "classical", "swapped_goal")


def layouts(bank):
    return [(start + i, room) for start in BLOCKS[bank] for i, room in enumerate(ROOMS)]


def donor(index):
    # Exchange goals between rooms in the same block (office<->workshop, bay<->cell).
    return index ^ 1


def failure(row):
    if row["success"]:
        return None
    if row["reason"]:
        return row["reason"]
    nut = next((k for k in row["max_contact_lift_mm"] if "nut" in k), None)
    if nut is None or nut not in row["first_contact"]:
        return "no nut contact"
    if row["max_contact_lift_mm"][nut] < 20:
        return "contact without lift"
    return "released off target"


def goal_packet(eng, env, seed, room):
    env.configure_episode("three_view", 1200, None)
    env.render = True
    raw = env.reset(seed, options={"profile": "public", "room": room})
    return eng.schema.encode_obs(env.spec, 0, raw, 90)["goal"]


def run(args):
    import cv2
    cv2.setNumThreads(1)
    weights = args.weights.resolve()
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Unexpected learned waypoint checkpoint")
    cases = layouts(args.bank)
    for seed, _ in cases:
        check_seed(seed)
    eng = engine.load()
    os.environ["RC_WEIGHTS_DIR"] = str(args.release.resolve() / "weights")
    with TemporaryDirectory() as tmp:
        stage = export(Path(tmp) / "source", args.release)
        sys.path.insert(0, str(stage))
        from fastener_goals.policy import FastenerPolicy
        from .policy import GreyWaypointPolicy, SwappedGoal
        here = Path(__file__).parent
        report = dict(task=TASK, bank=args.bank, weights_sha256=WEIGHTS_SHA256, engine=engine.provenance(eng),
                      opencv=cv2.__version__, source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                             for p in sorted(here.glob("*.py"))}, pairs=[])
        begin = time.perf_counter()
        env = engine.task_env(eng, TASK)
        try:
            goals = [goal_packet(eng, env, seed, room) for seed, room in cases]
            for i, (seed, room) in enumerate(cases):
                builders = {"waypoint": lambda: GreyWaypointPolicy(weights),
                            "classical": FastenerPolicy,
                            "swapped_goal": lambda: SwappedGoal(GreyWaypointPolicy(weights), goals[donor(i)])}
                pair = dict(seed=seed, room=room, goal_donor=list(cases[donor(i)]))
                for mode in MODES:
                    policy = builders[mode]()
                    policy.load()
                    row = episode(eng, env, policy, room, seed, "episode")
                    row["failure"] = failure(row)
                    pair[mode] = row
                    print(seed, room, mode, row["success"], round(row["score"], 2), row["steps"],
                          row["max_contact_lift_mm"], row["failure"], flush=True)
                for field in ("initial_state", "initial_images", "instruction"):
                    if len({pair[m][field] for m in MODES}) != 1:
                        raise RuntimeError(f"Paired reset mismatch in {field}")
                report["pairs"].append(pair)
                report["wall_s"] = round(time.perf_counter() - begin, 2)
                args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
        finally:
            env.close()
    report["counts"] = {m: sum(p[m]["success"] for p in report["pairs"]) for m in MODES}
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(report["counts"], report["wall_s"], "s")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bank", choices=BLOCKS, default="new")
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output path")
    run(args)
