"""Run each frozen policy against identical native resets; scores never enter act()."""

import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.sim.engine import provenance
from data_pipeline.transfer_counterfactual.collect import select_goal
from data_pipeline.transfer_teacher.capture import pad_contacts, pad_geom_ids, state_hash
from data_pipeline.transfer_world import TransferWorld, cases
from evaluation.challengers.constraints.benchmark import final_predicates
from evaluation.challengers.constraints.controller import ConstraintController

from .fit import sha
from .panel import CONFIRMATION, HORIZON
from .policy import LearnedController, VIEWS

MODES = ("learned", "goal_shuffle", "classical", "hold")


def scene(trial, engine):
    case = next(c for c in cases() if c.case_id == trial.parent and c.split in {"development", "validation"})
    w = TransferWorld(case, engine)
    if trial.branch is not None:
        select_goal(w, trial.branch)
    w.reset()
    return w


def fingerprint(obs):
    h = hashlib.sha256(json.dumps([obs["instruction"], obs["proprio"]], sort_keys=True).encode())
    for group in ("images", "goal"):
        for v in VIEWS:
            h.update(obs[group][v].tobytes())
    return h.hexdigest()


def rollout(trial, mode, foreign_goal, engine, weights):
    with scene(trial, engine) as w:
        obs = w.observe()
        reset = fingerprint(obs)
        physical_reset = state_hash(w)
        ref = w.teacher_scene()["goals"]
        parts = {w.data.body(g["object"]).id: g["object"] for g in ref}
        pads = pad_geom_ids(w.model)
        assert len(ref) == 1 and pads
        name = ref[0]["object"]
        start_z = w.data.body(name).xpos[2]
        start = time.perf_counter()
        policy = ConstraintController() if mode == "classical" else (
            None if mode == "hold" else LearnedController(weights))
        init_s = time.perf_counter() - start
        calls, latency, stages, lift, pad_steps = 0, 0., [], 0., 0
        score = w.score()
        while not score["done"] and w.steps < HORIZON:
            if w.steps and policy is not None:
                obs = w.observe()
            if mode == "goal_shuffle":
                obs = {**obs, "goal": foreign_goal}
            t = time.perf_counter()
            if policy is None:
                actions, stage = np.tile([0.] * 6 + [1.], (4, 1)), "hold"
            else:
                actions = policy.act(obs)
                stage = policy.stage if mode == "classical" else policy.status
            latency += time.perf_counter()-t
            calls += 1
            if not stages or stages[-1][1] != stage:
                stages.append([w.steps, stage])
            if (actions.shape != (4, 7) or not np.isfinite(actions).all()
                    or (np.abs(actions[:, :6]) > .05).any()
                    or ((actions[:, 6] < 0) | (actions[:, 6] > 1)).any()):
                raise ValueError("Policy emitted invalid event commands")
            for action in actions:
                score = w.step(action)
                if name in pad_contacts(w, parts, pads):
                    lift = max(lift, float(w.data.body(name).xpos[2] - start_z))
                    pad_steps += 1
                if score["done"] or w.steps >= HORIZON:
                    break
        row = dict(case=trial.name, mode=mode, initial_observation_sha256=reset,
                   initial_physics_sha256=physical_reset, score=score, stages=stages,
                   pad_contact_steps=pad_steps, max_pad_contact_lift_m=lift,
                   final=final_predicates(w, ref[0]), calls=calls, load_s=init_s, policy_s=latency)
        return row, provenance(w.eng)


def run(engine, model_dir, out):
    start = time.perf_counter()
    weights = model_dir / "model.npz"
    train = json.loads((model_dir / "fit.json").read_text())
    if train["model_sha256"] != sha(weights):
        raise ValueError("Checkpoint differs from training record")
    train_groups = {p["scene_group"] for p in train["parents"]}
    if train_groups.intersection(t.parent for t in CONFIRMATION):
        raise ValueError("Training/evaluation scene overlap")
    if out.exists():
        raise FileExistsError(out)
    goals = []
    for trial in CONFIRMATION:
        with scene(trial, engine) as w:
            goals.append(w.observe()["goal"])
    rows = []
    for i, trial in enumerate(CONFIRMATION):
        for mode in MODES:
            row, runtime = rollout(trial, mode, goals[i ^ 1], engine, weights)
            if mode == "goal_shuffle":
                row["goal_donor"] = CONFIRMATION[i ^ 1].name
            rows.append(row)
            print(trial.name, mode, row["score"]["success"],
                  round(row["max_pad_contact_lift_m"], 3), flush=True)
        if len({(r["initial_physics_sha256"], r["initial_observation_sha256"])
                for r in rows[-len(MODES):]}) != 1:
            raise ValueError("Unmatched reset across conditions")
    here = Path(__file__).parent
    result = dict(model_sha256=sha(weights), fit_sha256=sha(model_dir / "fit.json"),
                  horizon=HORIZON, runtime=runtime, machine=platform.machine(),
                  numpy=np.__version__, opencv=cv2.__version__, elapsed_s=time.perf_counter()-start,
                  process_peak_rss_native_units=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  source_sha256={p.name: sha(p) for p in sorted(here.glob("*.py"))}, rows=rows)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.engine, args.model_dir, args.out)
