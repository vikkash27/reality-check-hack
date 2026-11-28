"""Frozen exploratory phase-qualified controls on development and fresh public resets."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from evaluation.scale_public_fit import runner
from training.scale_public_fit.model import digest
from training.scale_public_fit.phase_locked import PhaseLockedCorrection

ARMS = ("shadow", "zero", "flux", "rgb", "state")


def cases():
    original = [dict(r, panel="development") for r in runner.cases("development")]
    fresh = [
        dict(seed=seed, task="bolt_to_tray" if i < 2 else "bolt_and_nut_to_fixture",
             room=runner.ROLES[i], dx_m=0, panel="fresh")
        for i, seed in enumerate((27193500, 27193501, 27193516, 27193517))
    ]
    return original + fresh


def trial(job):
    case, arm, weights, dest, loader = job
    sys.path.insert(0, str(loader))
    from scale_public import protocol

    original_stock = protocol.stock
    stock = original_stock()
    original_runtime, original_make = stock.runtime, stock.make_env
    state = {"step_rows": [], "enabled_calls": 0, "learned_rows": 0}
    records = []
    controller = PhaseLockedCorrection()
    zero_control = PhaseLockedCorrection()
    contacts = defaultdict(lambda: dict(first_pad=None, first_bilateral=None,
                                       first_lift_10mm=None, max_bilateral_lift_mm=0.0,
                                       first_goal_met=None))

    def runtime():
        engine, executor = original_runtime()

        class Observed(executor):
            def act(self, packet):
                result = super().act(packet)
                state["packet"] = packet
                state["phase"] = str(self.diagnostics().get("stage", "unknown"))
                return result

        return engine, Observed

    def commands(base, prediction, mode, opening):
        if mode == "shadow":
            state["step_rows"] = [False] * len(base)
            state["gate"] = dict(enabled=False, phase=state["phase"])
            return base
        args = (opening, state["phase"], state["packet"]["proprio"])
        sent = controller(base, prediction, mode, *args)
        zero = zero_control(base, prediction, "zero", *args)
        state["step_rows"] = list(np.max(np.abs(sent - zero), axis=1) > 1e-7)
        state["gate"] = controller.diagnostics.copy()
        state["enabled_calls"] += int(controller.diagnostics["enabled"])
        return sent

    def make_env(engine, selected):
        env = original_make(engine, selected)
        reset, step = env.reset, env.step

        def reset_observed(*args, **kwargs):
            result = reset(*args, **kwargs)
            state["initial"] = {p: env.part_pose(p)[0].copy() for p in env.part_body}
            state["pads"] = {i for i in range(env.model.ngeom)
                             if (env.model.geom(i).name or "").endswith(("left_pad1", "right_pad1"))}
            assert len(state["pads"]) == 2
            return result

        def step_observed(command):
            result = step(command)
            changed = state["step_rows"].pop(0)
            state["learned_rows"] += int(changed)
            touching = defaultdict(set)
            for contact in env.data.contact[:env.data.ncon]:
                if contact.dist > 0:
                    continue
                for pad, part in ((int(contact.geom1), int(contact.geom2)),
                                  (int(contact.geom2), int(contact.geom1))):
                    if pad in state["pads"] and part in env._geom_part:
                        touching[env._geom_part[part]].add(pad)
            goal_states = {}
            for goal in env.last_eval.goals:
                name = goal.goal.part
                summary = contacts[name]
                lift = float(1000 * (env.part_pose(name)[0][2] - state["initial"][name][2]))
                if touching[name] and summary["first_pad"] is None:
                    summary["first_pad"] = env.step_count
                if len(touching[name]) == 2:
                    if summary["first_bilateral"] is None:
                        summary["first_bilateral"] = env.step_count
                    summary["max_bilateral_lift_mm"] = max(summary["max_bilateral_lift_mm"], lift)
                if touching[name] and lift >= 10 and summary["first_lift_10mm"] is None:
                    summary["first_lift_10mm"] = env.step_count
                if goal.met and summary["first_goal_met"] is None:
                    summary["first_goal_met"] = env.step_count
                goal_states[name] = dict(met=bool(goal.met), released=bool(goal.released),
                                         pose_ok=bool(goal.pose_ok), at_rest=bool(goal.at_rest),
                                         wrong_seat=goal.wrong_seat, distance_m=float(goal.distance))
            state["final_goals"] = goal_states
            state["safety_peaks"] = dict(env.safety_peaks)
            records.append(dict(step=env.step_count, phase=state["phase"],
                                learned_changes_row=bool(changed), gate=state["gate"],
                                action=[*command.values, command.gripper],
                                offline_only=dict(goals=goal_states,
                                                  contact_parts=[name for name, pads in touching.items() if pads],
                                                  protective_stop=env.protective_stop)))
            return result

        env.reset, env.step = reset_observed, step_observed
        return env

    stock.runtime, stock.make_env = runtime, make_env
    protocol.stock = lambda: stock
    runner.commands = commands
    try:
        runner.trial(job)
    finally:
        protocol.stock = original_stock
        stock.runtime, stock.make_env = original_runtime, original_make
    path = dest / f"{case['seed']}-{arm}.json"
    report = json.loads(path.read_bytes())
    report.update(panel=case["panel"], learned_enabled_calls=state["enabled_calls"],
                  learned_changed_rows=state["learned_rows"], contacts=dict(contacts),
                  final_goals=state["final_goals"], safety_peaks=state["safety_peaks"])
    path.write_text(json.dumps(report, indent=2))
    with gzip.open(dest / f"{case['seed']}-{arm}-trace.jsonl.gz", "wt") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def run(weights, dest, loader, workers):
    selected = cases()
    fit = json.loads((weights / "fit.json").read_bytes())
    if len(fit["parents"]) != 300:
        raise ValueError("this experiment requires the verified 300-parent fit")
    if {c["seed"] for c in selected} & set(fit["parents"]):
        raise ValueError("training and evaluation parents overlap")
    models = {mode: digest(weights / f"{mode}.npz") for mode in ("flux", "rgb", "state")}
    if any(fit["modes"][mode]["weights_sha256"] != sha for mode, sha in models.items()):
        raise ValueError("model changed after fit")
    config = dict(cases=selected, arms=ARMS, models=models, fit=digest(weights / "fit.json"),
                  evaluator=digest(Path(__file__)),
                  controller=digest(Path(__file__).parents[3] / "training/scale_public_fit/phase_locked.py"),
                  hypothesis="Use learned target directions only during high-clearance open-gripper approach/orient when gripper phase and direction agree. Retain matched-zero target-history lag and phase gripper authority.",
                  sealed_cases_used=False)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "freeze.json").write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(trial, [(case, arm, weights, dest, loader) for case in selected for arm in ARMS]))
    rows = [json.loads((dest / f"{case['seed']}-{arm}.json").read_bytes()) for case in selected for arm in ARMS]
    for case in selected:
        group = [r for r in rows if r["seed"] == case["seed"]]
        assert len({r["initial_hash"] for r in group}) == 1
        assert len({json.dumps(r["reset_camera_sha256"], sort_keys=True) for r in group}) == 1
    summary = {}
    for panel in ("development", "fresh"):
        summary[panel] = {}
        for arm in ARMS:
            group = [r for r in rows if r["arm"] == arm and r["panel"] == panel]
            summary[panel][arm] = dict(cases=len(group), completions=sum(r["success"] for r in group),
                                     mean_score=float(np.mean([r["score"] for r in group])),
                                     stops=sum(bool(r["protective_stop"]) for r in group),
                                     learned_rows=sum(r["learned_changed_rows"] for r in group),
                                     bilateral_lift_cases=sum(any(c["max_bilateral_lift_mm"] >= 10 for c in r["contacts"].values()) for r in group))
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "dest", "loader"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.weights, args.dest, args.loader, args.workers)
